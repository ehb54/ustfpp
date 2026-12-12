"""Read the advisory pilot's records back out and report what they show.

WHAT THIS IS. During the window the production hook writes one row per eligible
submission into gfac.runtime_prediction, before the job's outcome exists. This
joins those rows to what the jobs actually did and produces the two sets of
numbers the protocol asks for: engineering (did it run, how often, how fast,
what failed) and policy (was the recommendation any good).

WHAT IT DOES NOT DO. It does not connect to a LIMS host. The records and the
outcomes arrive as two tab-separated files, because retrieval is a deployment
step and this has to run on a machine with the analysis environment and no
production credentials.

THE PART THAT IS EASY TO GET WRONG. A readout that quietly drops rows it cannot
use will report a flattering number. Three populations are therefore counted
and reported separately rather than filtered away:

  attempts with no record     the hook did not run, or its write was lost
  records with no outcome     the job has not finished, or cannot be joined
  records with no prediction  unsupported, input_error, artifact_error

Only the fourth population, records with both a prediction and an outcome,
carries the policy comparison. Every denominator says which population it is
over, and a run that cannot reconcile its records says so rather than
proceeding.

THE COMPARISON. Three arms on identical predictions, so the only thing that
differs is the policy:

  candidate   min(k x prediction, reference), rounded up to minutes, floor 60s
  gated       the candidate where the gate accepted, the reference otherwise
  reference   the incumbent formula, unchanged

Paired, over the same jobs, with a day-block bootstrap: submissions from one
day share a workload and are not independent.

Reported per family as well as pooled. Each family has its own model, its own
multiplier and its own incumbent formula, so a single pooled number is an
average weighted by whatever mix of work the window happened to see.

USAGE

    python -m pearc27.readout_advisory --records records.tsv \\
        --outcomes outcomes.tsv --out <dir> [--attempts N] [--requests requests.tsv] \\
        [--thresholds thresholds.json] [--window window.json] \\
        [--historical-inputs inputs.json] [--as-of <UTC time>] [--artifacts <dir>]

records.tsv is a dump of gfac.runtime_prediction. outcomes.tsv needs us3_db,
request_id, cpu_time and CPUCount, and optionally result_completed. --attempts
is the number of eligible submissions the window saw, from the LIMS side; give
it and coverage is reported against it, omit it and coverage against attempts
is reported as unknown rather than assumed to be complete.

requests.tsv has one row per job back through the calibration period: us3_db,
request_id, method, submitterGUID, submit_time and end_time in UTC, cpu_time and
queue_status. thresholds.json and inputs.json come from readout_calibration.
window.json holds what is recorded before the window opens. --artifacts is a
directory holding every artifact installed during the window; each ok row is
rescored from its stored vector with the artifact its hash names. An input not given
leaves its analysis uncomputed, and the report's limits say so.
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import readout_pilot as pilot
from .policy import clopper_pearson_upper, minute, verdict_a9, waste

#: Statuses that mean a recommendation was produced.
PRODUCED = ('ok',)

#: Day-block bootstrap resamples, and the interval's coverage.
RESAMPLES = 2000
LEVEL = 0.95

#: The record schema this readout understands.
SCHEMA = '1'

#: Fewest days of records a family needs before an interval is reported. The
#: bootstrap resamples days, so an interval over a handful of them says more
#: about the blocks than about the policy.
MIN_DAYS = 14


def read_records(path):
    """The pilot's rows, with the types the comparison needs."""
    r = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, na_values=['NULL', ''])

    required = ['us3_db', 'request_id', 'status', 'record_schema', 'artifact_sha256',
                'decided_at', 'formula_reference_seconds']
    missing = [c for c in required if c not in r.columns]

    if missing:
        raise SystemExit(f'records are missing required columns: {missing}')

    for column in ('prediction_seconds', 'multiplier', 'allowance_seconds',
                   'formula_reference_seconds', 'maxwall_reference_seconds', 'requested_ranks', 'evaluate_us',
                   'gate_accepted', 'request_id'):
        if column in r.columns:
            r[column] = pd.to_numeric(r[column], errors='coerce')

    r['decided_at'] = pd.to_datetime(r['decided_at'], errors='coerce', utc=True)
    r['day'] = r['decided_at'].dt.floor('D')

    return r


def read_outcomes(path):
    """What the jobs did, keyed the way the records are keyed."""
    o = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, na_values=['NULL', ''])

    required = ['us3_db', 'request_id', 'cpu_time']
    missing = [c for c in required if c not in o.columns]

    if missing:
        raise SystemExit(f'outcomes are missing required columns: {missing}')

    for column in ('request_id', 'cpu_time', 'CPUCount', 'result_completed'):
        if column in o.columns:
            o[column] = pd.to_numeric(o[column], errors='coerce')

    return o


def check_provenance(records):
    """
    One frozen artifact per family, one adapter, one schema for the whole window.

    PER FAMILY, NOT OVERALL. A host serving three families writes three
    artifact hashes, which is correct and must not read as a model that changed
    mid-window. What would invalidate a family's result is a second hash under
    that family: the evaluation would then not be of one model, and averaging
    over it would hide that.
    """
    per_family = {
        str(family): sorted(rows.artifact_sha256.dropna().unique().tolist())
        for family, rows in records.groupby(records.get('family', pd.Series('(unrecorded)', index=records.index)).fillna('(unrecorded)'))
    }

    return dict(
        artifacts_by_family=per_family,
        adapters=sorted(records.get('adapter_version', pd.Series(dtype=str)).dropna().unique().tolist()),
        schemas=sorted(records.record_schema.dropna().unique().tolist()),
        one_artifact_per_family=all(len(v) <= 1 for v in per_family.values()),
        families_with_more_than_one_artifact=sorted(k for k, v in per_family.items() if len(v) > 1),
        schema_understood=set(records.record_schema.dropna().unique()) <= {SCHEMA},
    )


def reconcile(records, outcomes, attempts=None, excluded_keys=frozenset()):
    """
    Account for every row, in both directions.

    Coverage against attempts needs a number from the LIMS side; without it
    the answer is unknown, which is reported as such.
    """
    read = len(records)
    records, repeated, keyless = pilot.split_duplicate_keys(records)
    repeated_keys = pilot.key_set(repeated)
    outcomes, repeated_outcomes, _ = pilot.split_duplicate_keys(outcomes)
    repeated_outcome_keys = pilot.key_set(repeated_outcomes)

    # Neither of two conflicting outcomes can be trusted, so the record leaves too.
    conflicted = pilot.has_key_in(records, repeated_outcome_keys)
    without_one_outcome = int(conflicted.sum())
    records = records[~conflicted]
    outcomes = outcomes[~pilot.has_key_in(outcomes, repeated_keys)]

    # An excluded record did have its hook run, so its outcome is not a missed one.
    of_excluded = pilot.has_key_in(outcomes, excluded_keys)
    outcomes = outcomes[~of_excluded]

    joined = records.merge(
        outcomes, on=['us3_db', 'request_id'], how='left',
        suffixes=('', '_outcome'), validate='one_to_one',
    )

    produced = joined.status.isin(PRODUCED)
    has_outcome = joined.cpu_time.notna() & (joined.cpu_time > 0)

    # An unfinished or failed job has no outcome the comparison can use.
    unfinished = (joined.get('queue_status', pd.Series(index=joined.index, dtype=object))
                  .astype(str).str.lower().isin(['queued', 'running']))
    stopped = (joined.get('queue_status', pd.Series(index=joined.index, dtype=object))
               .astype(str).str.lower().isin(['failed', 'aborted']))
    not_completed = ((stopped | pd.to_numeric(joined.get('result_completed', pd.Series(index=joined.index, dtype=float)),
                                              errors='coerce').eq(0)) & ~unfinished)
    has_outcome = has_outcome & ~unfinished & ~not_completed

    keys = pilot.key_set(records)
    outcome_keys = pilot.key_set(outcomes)
    distinct = len(records) + len(repeated_keys) + without_one_outcome

    # Three reasons a record carries no usable outcome, and only the last is a
    # problem with the readout. A record with no prediction had no job to join;
    # a record whose attempt is not in the outcomes is a job that has not
    # finished or was not collected, which is expected mid-window; a record
    # whose attempt IS in the outcomes but with no positive runtime is an
    # outcome that cannot be used, and that would quietly shrink the comparison.
    in_outcomes = pd.Series(
        [tuple(k) in outcome_keys for k in joined[['us3_db', 'request_id']].to_numpy()],
        index=joined.index,
    )
    joined['awaiting_outcome'] = produced & (~in_outcomes | unfinished)
    awaiting = int(joined.awaiting_outcome.sum())
    failed = int((produced & not_completed).sum())
    unusable = int((produced & in_outcomes & ~has_outcome & ~unfinished & ~not_completed).sum())

    # Outcomes with no record: the hook did not run, or its write was lost.
    outcomes_without_record = sorted(outcome_keys - keys)

    coverage = dict(
        records=len(records),
        attempts=attempts,
        records_read=read,
        distinct_attempts_recorded=distinct,
        duplicate_keys=len(repeated_keys),
        duplicate_rows_excluded=len(repeated),
        duplicate_outcome_keys=len(repeated_outcome_keys),
        records_excluded_for_a_duplicate_outcome=without_one_outcome,
        records_without_a_key=len(keyless),
        records_per_attempt=(distinct / attempts) if attempts else None,
        attempts_without_record=(attempts - distinct) if attempts else None,
        outcomes=len(outcomes),
        outcomes_without_record=len(outcomes_without_record),
        outcomes_of_excluded_records=int(of_excluded.sum()),
        records_with_a_prediction=int(produced.sum()),
        records_with_an_outcome=int(has_outcome.sum()),
        comparable=int((produced & has_outcome).sum()),
        records_without_a_prediction=int((~produced).sum()),
        records_awaiting_an_outcome=awaiting,
        records_with_an_unusable_outcome=unusable,
        records_of_a_job_that_did_not_complete=failed,
    )

    if attempts and distinct > attempts:
        coverage['warning'] = ('more records than attempts: the attempt count or the'
                               ' record set does not describe the same window')

    return joined, produced, has_outcome, coverage


def failures_by_reason(records):
    """Why no recommendation was produced, counted. Not a ranking, an inventory."""
    unavailable = records[~records.status.isin(PRODUCED)]
    by_status = unavailable.status.value_counts().to_dict()

    # Reasons are free text from the adapter, so group on the leading phrase
    # rather than the whole string, which carries the offending field's name.
    reasons = (unavailable.get('reason', pd.Series(dtype=str)).dropna()
               .str.slice(0, 60).value_counts().head(20).to_dict())

    return dict(by_status={str(k): int(v) for k, v in by_status.items()},
                by_reason={str(k): int(v) for k, v in reasons.items()},
                share_of_records=float(len(unavailable) / len(records)) if len(records) else None)


def overhead(records):
    """What the advisory cost, from the durations it recorded itself."""
    us = records.evaluate_us.dropna() if 'evaluate_us' in records else pd.Series(dtype=float)

    if us.empty:
        return dict(measured=0)

    return dict(
        measured=int(len(us)),
        median_us=float(us.median()),
        p95_us=float(us.quantile(0.95)),
        p99_us=float(us.quantile(0.99)),
        max_us=float(us.max()),
        # The first evaluation in a process also loads the artifact, so the
        # tail is expected to be heavier than the body.
        note='each row is one evaluation, measured before its record is written; the first in a process also loads the artifact',
        scope=('evaluate_us runs from the call site, after the switch, through class and artifact loading,'
               ' connection checkout, the database reads and the evaluation; it leaves out only the record write'),
    )


def reference_of(frame):
    """The formula comparison's reference: resolved when available, else the live cap."""
    column = 'comparison_reference' if 'comparison_reference' in frame else 'formula_reference_seconds'

    return frame[column].to_numpy(float)


def core_counts(frame):
    """Recorded core counts, zero where absent so the row leaves weighted figures only."""
    cores = frame.get('CPUCount', pd.Series(np.nan, index=frame.index)).to_numpy(float)
    has_cores = np.isfinite(cores) & (cores > 0)

    return np.where(has_cores, cores, 0.0), has_cores


def arms(frame):
    """
    The three allowances, on identical predictions and one cap.

    The second value is the candidate at the host's live cap, recomputed here
    only to compare with the record: agreement means the deployed arithmetic and
    this readout's arithmetic are the same.
    """
    prediction = frame.prediction_seconds.to_numpy(float)
    live = frame.formula_reference_seconds.to_numpy(float)
    reference = reference_of(frame)
    k = frame.multiplier.to_numpy(float)

    # Every arm uses one cap, so a difference between arms is not a difference in caps.
    candidate = minute(np.minimum(k * prediction, reference))
    at_live_cap = minute(np.minimum(k * prediction, np.where(np.isfinite(live), live, np.inf)))
    gate_accepted = frame.gate_accepted.fillna(0).to_numpy(bool)
    allowances = dict(
        candidate=candidate,
        gated=np.where(gate_accepted, candidate, reference),
        reference=reference,
    )

    if 'last2_allowance' in frame and np.isfinite(frame.last2_allowance.to_numpy(float)).all():
        allowances['last2'] = frame.last2_allowance.to_numpy(float)

    if 'last2_fixed_allowance' in frame and np.isfinite(frame.last2_fixed_allowance.to_numpy(float)).all():
        allowances['last2_fixed'] = frame.last2_fixed_allowance.to_numpy(float)

    return allowances, at_live_cap


def policy_measures(frame, allowances):
    """
    Per-arm measures over the comparable population.

    Core-weighted figures use the recorded rank count. Where it is absent the
    row contributes to the unweighted figures only, which is stated rather than
    imputed: a missing rank count is not one core.
    """
    y = frame.cpu_time.to_numpy(float)
    reference = allowances['reference']
    c, has_cores = core_counts(frame)

    waste_reference, _ = waste(y, reference, c)
    out = {}

    for name, allowance in allowances.items():
        over = y > allowance
        burned, doublings = waste(y, allowance, c)

        out[name] = dict(
            jobs=int(len(y)),
            allowance_ratio_total=float(allowance.sum() / reference.sum()),
            allowance_ratio_core_weighted=(float((c * allowance).sum() / (c * reference).sum())
                                           if has_cores.any() else None),
            shortfall_rate=float(over.mean()),
            shortfalls=int(over.sum()),
            shortfall_rate_interval=pilot.exact_interval(int(over.sum()), len(y)),
            beyond_the_reference_cap=int((y > reference).sum()),
            gross_rerun_waste_core_seconds=float(burned.sum()),
            incremental_waste_core_seconds=float((burned - waste_reference).sum()),
            max_doublings=int(doublings.max()) if len(doublings) else 0,
        )

    out['_core_weighting'] = dict(
        rows_with_a_rank_count=int(has_cores.sum()),
        rows_without=int((~has_cores).sum()),
        note='core-weighted ratios cover only rows with a recorded rank count',
    )

    return out


def prediction_error(frame, column='prediction_seconds'):
    """How wrong the predictions were, in the units a reader can act on."""
    y = frame.cpu_time.to_numpy(float)
    p = frame[column].to_numpy(float)
    usable = np.isfinite(y) & np.isfinite(p) & (y > 0) & (p > 0)

    if not usable.any():
        return dict(jobs=0)

    ratio = p[usable] / y[usable]
    log_error = np.log10(ratio)

    return dict(
        jobs=int(usable.sum()),
        median_ratio=float(np.median(ratio)),
        median_absolute_log10_error=float(np.median(np.abs(log_error))),
        within_2x=float(np.mean((ratio >= 0.5) & (ratio <= 2.0))),
        within_10x=float(np.mean((ratio >= 0.1) & (ratio <= 10.0))),
        underestimates=float(np.mean(ratio < 1.0)),
    )


def day_block_interval(frame, values, statistic, seed=20261004, level=LEVEL):
    """
    A paired interval by resampling days, not rows.

    Submissions from one day share a workload, a user and a cluster state, so a
    row bootstrap understates the spread. Days are the block.
    """
    days = frame.day.to_numpy()
    dated = np.flatnonzero(~pd.isna(days))
    unique = pd.unique(days[dated])

    if len(unique) < 2:
        return None

    rng = np.random.default_rng(seed)
    index = {d: np.flatnonzero(days == d) for d in unique}
    draws = []

    for _ in range(RESAMPLES):
        picked = rng.choice(unique, len(unique), replace=True)
        rows = np.concatenate([index[d] for d in picked])
        draws.append(statistic(values, rows))

    # A resample holding only rows with no core count has no weighted figure.
    lo, hi = np.nanquantile(draws, [(1 - level) / 2, 1 - (1 - level) / 2])

    # A row with no day is never resampled, so it stays out of the point too.
    return dict(point=float(statistic(values, dated)),
                lo=float(lo), hi=float(hi), days=int(len(unique)), resamples=RESAMPLES)


def paired_differences(frame, allowances):
    """
    Candidate against reference, on the same jobs, with day-block intervals.

    Reported as differences rather than two separate numbers: the question is
    what the policy would have changed, and a difference over identical
    predictions is the only form of that question with an answer.
    """
    out = {name: paired_arm(frame, allowance, allowances['reference'])
           for name, allowance in allowances.items() if name != 'reference'}

    for baseline in ('last2', 'last2_fixed'):
        if baseline in allowances:
            for name in ('candidate', 'gated'):
                out[f'{name}_vs_{baseline}'] = paired_arm(frame, allowances[name], allowances[baseline])

    return out


def ratio_of_sums(values, rows):
    bottom = values[1][rows].sum()

    return float(values[0][rows].sum() / bottom) if bottom > 0 else float('nan')


def paired_arm(frame, allowance, other):
    """One arm against another on the same jobs, with a day-block interval on every measure."""
    y = frame.cpu_time.to_numpy(float)
    c, has_cores = core_counts(frame)
    burned, _ = waste(y, allowance, c)
    burned_other, _ = waste(y, other, c)
    weighted = has_cores.any()
    out = dict(
        allowance_ratio=day_block_interval(frame, (allowance, other), ratio_of_sums),
        allowance_ratio_core_weighted=(day_block_interval(frame, (c * allowance, c * other), ratio_of_sums)
                                       if weighted else None),
        shortfall_rate_difference=day_block_interval(
            frame, (y > allowance, y > other),
            lambda v, rows: float(v[0][rows].mean() - v[1][rows].mean())),
        # Per core-second of runtime, the protocol's normalisation of rerun waste.
        waste_difference_per_core_second=(day_block_interval(frame, (burned - burned_other, c * y), ratio_of_sums)
                                          if weighted else None),
        waste_difference_core_seconds=(day_block_interval(
            frame, burned - burned_other, lambda v, rows: float(v[rows].sum())) if weighted else None),
    )

    for name, interval in out.items():
        if interval is not None:
            interval['reading'] = pilot.interval_reading(interval, 1.0 if 'ratio' in name else 0.0)

    out['joint_reading'] = pilot.joint_reading(
        out['allowance_ratio'], out['shortfall_rate_difference'], out['waste_difference_per_core_second'])

    return out


def policy_block(comparable):
    """
    The policy comparison over one population.

    Factored out because it is run twice: once pooled and once per family. A
    pooled figure over three families is an average weighted by whatever mix of
    work the window happened to see, so it answers a question nobody asked. The
    per-family figures are the ones a reader can act on, and the pooled one is
    kept because it is what the window as a whole did.
    """
    allowances, at_live_cap = arms(comparable)
    recorded = comparable.allowance_seconds.to_numpy(float)
    agree = np.isfinite(recorded) & np.isclose(recorded, at_live_cap)

    return dict(
        comparable=len(comparable),
        # The host computed an allowance; so did this. They must agree, or one
        # of the two arithmetics is not the one that ran.
        recorded_allowance_agrees=dict(
            rows=int(np.isfinite(recorded).sum()),
            agreeing=int(agree.sum()),
            all_agree=bool(agree[np.isfinite(recorded)].all()) if np.isfinite(recorded).any() else None,
        ),
        prediction_error=prediction_error(comparable),
        measures=policy_measures(comparable, allowances),
        paired_vs_reference=paired_differences(comparable, allowances),
    )


def by_family(comparable):
    """
    The same comparison for each family separately.

    Each family has its own model, its own multiplier and its own incumbent
    formula, so they are three results rather than one. A family with too few
    comparable jobs for a day-block interval reports its count and says so,
    because an interval over three days is not an interval.
    """
    return {str(family): policy_cell(rows.reset_index(drop=True))
            for family, rows in comparable.groupby(comparable.family.fillna('(unrecorded)'))}


def policy_cell(rows):
    """One reported group: the full block, with intervals withheld when it has too few days."""
    if rows.day.nunique() < MIN_DAYS:
        # The interval is withheld, not the arithmetic check: whether the
        # host's recorded allowance matches this readout's is a statement
        # about the deployed code and does not depend on the day count.
        allowances, at_live_cap = arms(rows)
        recorded = rows.allowance_seconds.to_numpy(float)
        agree = np.isfinite(recorded) & np.isclose(recorded, at_live_cap)

        return dict(
            comparable=len(rows),
            days=int(rows.day.nunique()),
            note=f'fewer than {MIN_DAYS} days of records, so no interval is reported',
            recorded_allowance_agrees=dict(
                rows=int(np.isfinite(recorded).sum()),
                agreeing=int(agree.sum()),
                all_agree=bool(agree[np.isfinite(recorded)].all()) if np.isfinite(recorded).any() else None,
            ),
            prediction_error=prediction_error(rows),
            measures=policy_measures(rows, allowances),
        )

    block = policy_block(rows)
    block['days'] = int(rows.day.nunique())

    return block


def by_family_and(comparable, column):
    """The same comparison within each family, split again by one more column."""
    out = {}

    for (family, value), rows in comparable.groupby([comparable.family.fillna('(unrecorded)'),
                                                     comparable[column].fillna('(unrecorded)')]):
        out.setdefault(str(family), {})[str(value)] = policy_cell(rows.reset_index(drop=True))

    return out


def attach_requests(records, requests=None):
    """Add method, user and submit time, and date each row by submission where it is known."""
    out = records.copy()
    decided = (out.decided_at - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()

    if requests is not None:
        columns = ['us3_db', 'request_id', 'method', 'submitter', 'submit_epoch', 'end_epoch', 'method_group']
        out = out.merge(requests[columns], on=['us3_db', 'request_id'], how='left', validate='many_to_one')
        out['event_epoch'] = out.submit_epoch.fillna(decided)
        days = pd.to_datetime(out.submit_epoch, unit='s', utc=True).dt.floor('D')
        out['day'] = days.fillna(out['day'])
    else:
        out['event_epoch'] = decided

    out['period'] = pilot.period_of(out.event_epoch)

    # A record of a request that named no family still has one once its method is known.
    if 'method' in out:
        known = out.method.map(pilot.family_of_method)
        recorded = out.get('family', pd.Series(index=out.index, dtype=object))
        out['family_recorded'] = recorded
        out['family'] = recorded.fillna(known)

    return out


def add_last2(frame, history, thresholds):
    """The Last-2 prediction and allowance per row, using each family's calibrated multiplier."""
    out = frame.copy()
    families = thresholds.get('families', {})
    multipliers = out.family.map(lambda f: (families.get(f, {}).get('last2') or {}).get('k'))

    out['last2_prediction'] = pilot.last2_predictions(out, history)
    out['last2_k'] = pd.to_numeric(multipliers, errors='coerce')
    out['last2_allowance'] = pilot.last2_allowances(out.last2_prediction, out.last2_k, out.comparison_reference)
    # A family the thresholds do not name has no Last-2 arm, which is not the formula arm.
    out.loc[~out.family.isin([f for f, v in families.items() if 'last2' in v]), 'last2_allowance'] = np.nan

    # Secondary: a multiplier fixed in advance, not chosen by the calibration rule.
    fixed = out.family.map(lambda f: (families.get(f, {}).get('last2_fixed') or {}).get('k'))
    if fixed.notna().any():
        out['last2_fixed_k'] = pd.to_numeric(fixed, errors='coerce')
        out['last2_fixed_allowance'] = pilot.last2_allowances(out.last2_prediction, out.last2_fixed_k,
                                                              out.comparison_reference)
        out.loc[out.last2_fixed_k.isna(), 'last2_fixed_allowance'] = np.nan

    return out


def last2_block(frame, thresholds):
    """Last-2 by family, with its formula fallbacks counted apart from jobs it could predict."""
    out = {}

    for family, rows in frame.groupby(frame.family.fillna('(unrecorded)')):
        rows = rows.reset_index(drop=True)
        covered = rows[rows.last2_prediction.notna()].reset_index(drop=True)
        entry = dict(
            multiplier=(thresholds.get('families', {}).get(family, {}).get('last2') or {}).get('k'),
            multiplier_on_all_jobs=(thresholds.get('families', {}).get(family, {}).get('last2') or {}).get('k_all_jobs'),
            jobs=len(rows),
            with_two_earlier_jobs=len(covered),
            fallback_to_formula=len(rows) - len(covered),
            fallback_share=float(1 - len(covered) / len(rows)),
        )

        if entry['multiplier'] is None:
            entry['note'] = 'no multiplier from calibration, so this arm equals the formula for every job'

        fixed_k = (thresholds.get('families', {}).get(family, {}).get('last2_fixed') or {}).get('k')
        if fixed_k is not None:
            entry['secondary_fixed_multiplier'] = dict(
                k=fixed_k,
                note='secondary comparison: fixed in advance, not chosen by the calibration rule, and not held to it',
            )

        if len(covered) and np.isfinite(covered.last2_allowance.to_numpy(float)).all():
            entry['covered_jobs'] = dict(
                prediction_error=prediction_error(covered, 'last2_prediction'),
                learned_prediction_error=prediction_error(covered),
                measures=policy_measures(covered, arms(covered)[0]),
            )

            if covered.day.nunique() >= MIN_DAYS:
                entry['covered_jobs']['median_absolute_log10_error_difference'] = day_block_interval(
                    covered,
                    (np.abs(np.log10(covered.prediction_seconds.to_numpy(float) / covered.cpu_time.to_numpy(float))),
                     np.abs(np.log10(covered.last2_prediction.to_numpy(float) / covered.cpu_time.to_numpy(float)))),
                    lambda v, r: float(np.median(v[0][r]) - np.median(v[1][r])))
                entry['covered_jobs']['paired_learned_vs_last2'] = paired_arm(
                    covered, arms(covered)[0]['candidate'], arms(covered)[0]['last2'])

        out[str(family)] = entry

    return out


def live_cap_versus_maxwall(frame):
    """How often the host's live cap gave a different allowance from the maxwall cap used in the results."""
    rows = frame[frame.maxwall_seconds.notna()].reset_index(drop=True) if 'maxwall_seconds' in frame \
        else frame.iloc[0:0]

    if rows.empty:
        return dict(rows=0, note='no row records maxwall_reference_seconds')

    allowances, at_live_cap = arms(rows)
    candidate = allowances['candidate']

    return dict(rows=len(rows),
                rows_where_the_live_cap_changes_the_allowance=int((at_live_cap != candidate).sum()),
                rows_where_the_live_cap_allows_more=int((at_live_cap > candidate).sum()),
                note='the live cap is used only to check the recorded allowance')


def historical_criteria(frame):
    """The registered criteria per family as a reference point; they authorize nothing."""
    return dict(
        note='a reference for interpretation, not authorization to change enforced limits',
        scope='registered for standard 2DSA, so another family\'s verdict is outside that registration',
        by_family={str(family): family_criteria(str(family), rows.reset_index(drop=True))
                   for family, rows in frame.groupby(frame.family.fillna('(unrecorded)'))},
    )


def family_criteria(family, frame):
    """One family's verdict under each arm, with the protocol's bounds and seed."""
    allowances = arms(frame)[0]
    y = frame.cpu_time.to_numpy(float)
    c, has_cores = core_counts(frame)
    out = dict(jobs=len(frame), registered_population=family == '2DSA')

    for name in ('candidate', 'gated'):
        allowance = allowances[name]
        over = y > allowance
        ratio = float(allowance.sum() / allowances['reference'].sum())
        entry = dict(allowance_ratio=ratio, exceedance_upper_95=clopper_pearson_upper(int(over.sum()), len(y)))

        if has_cores.any() and frame.day.nunique() >= MIN_DAYS:
            weighted = float((c * allowance).sum() / (c * allowances['reference']).sum())
            extra = waste(y, allowance, c)[0] - waste(y, allowances['reference'], c)[0]
            # The hi quantile at level 0.90 is the one-sided 95% upper bound.
            drawn = day_block_interval(frame, over, lambda v, rows: float(v[rows].mean()), seed=20261002, level=0.90)
            bound = day_block_interval(frame, (extra, c * y), ratio_of_sums, seed=20261002, level=0.90)
            # Amendment 9: the larger of the bootstrap and exact bounds.
            entry['exceedance_upper_95'] = max(entry['exceedance_upper_95'], drawn['hi'])
            entry.update(allowance_ratio_core_weighted=weighted, rerun_waste_upper_95=bound['hi'],
                         criteria=verdict_a9(ratio, weighted, entry['exceedance_upper_95'], bound['hi']))
        else:
            entry['criteria'] = 'not evaluated: needs core counts and enough days'

        out[name] = entry

    return out


def policy_or_note(frame):
    if frame.empty:
        return dict(comparable=0, note='no record in this population has both a prediction and an outcome')

    return policy_block(frame)


def problems(provenance, coverage, extra=()):
    """
    What makes the numbers untrustworthy, as opposed to merely incomplete.

    A coverage gap is a finding: submissions the hook missed and jobs that have
    not finished are both things the window is supposed to measure. These are
    different, and each one means some reported figure is not what it claims.
    """
    found = []

    if not provenance['schema_understood']:
        found.append(f"records carry a schema this readout does not understand: {provenance['schemas']}")

    for family in provenance['families_with_more_than_one_artifact']:
        found.append(f'{family} has more than one artifact in the window,'
                     ' so its result is not of one model')

    if coverage['records_with_an_unusable_outcome']:
        found.append(f"{coverage['records_with_an_unusable_outcome']} records join an outcome with no"
                     ' positive runtime, which silently shrinks the comparison')

    if coverage['attempts'] and coverage.get('distinct_attempts_recorded', coverage['records']) > coverage['attempts']:
        found.append('more records than attempts: the two do not describe the same window')

    if coverage.get('duplicate_keys'):
        found.append(f"{coverage['duplicate_keys']} (us3_db, request_id) keys have more than one record;"
                     f" all {coverage['duplicate_rows_excluded']} of those rows are excluded from the results")

    if coverage.get('duplicate_outcome_keys'):
        found.append(f"{coverage['duplicate_outcome_keys']} (us3_db, request_id) keys have more than one outcome;"
                     f" the {coverage['records_excluded_for_a_duplicate_outcome']} records joining them are"
                     ' excluded from the results')

    if coverage.get('records_without_a_key'):
        found.append(f"{coverage['records_without_a_key']} records have no usable (us3_db, request_id)"
                     ' and are excluded from the results')

    found.extend(extra)

    return found


def load_json(path):
    return json.loads(Path(path).read_text()) if path else None


def load_artifacts(path):
    """Every archived artifact in a directory, keyed by the sha256 of its bytes as the PHP side records it."""
    found = {}
    for file in sorted(Path(path).glob('*.json')):
        body = file.read_bytes()
        found[hashlib.sha256(body).hexdigest()] = json.loads(body)
    return found


def readout(records_path, outcomes_path, out, attempts=None, requests_path=None,
            thresholds_path=None, window_path=None, inputs_path=None, as_of=None, artifacts_path=None, z_levels=False):
    """The whole report."""
    out.mkdir(parents=True, exist_ok=True)

    raw = read_records(records_path)
    outcomes = read_outcomes(outcomes_path)
    thresholds = load_json(thresholds_path)
    window = load_json(window_path)
    historical = load_json(inputs_path)
    limits, extra = [], []

    if raw.empty:
        raise SystemExit('no records: nothing to read out')

    requests = history = None

    if requests_path:
        loaded = pilot.read_requests(requests_path)
        requests, repeated, _ = pilot.split_duplicate_keys(loaded)

        if len(repeated):
            extra.append(f"{len(pilot.key_set(repeated))} (us3_db, request_id) keys have more than one row in"
                         ' requests; they are left out of the method join and of every Last-2 history')
    else:
        limits.append('no requests file: custom-grid split, Last-2, late rows and submissions without a record'
                      ' are not computed, and rows are dated by decided_at')

    attached = attach_requests(raw, requests)
    reasons = pilot.exclusion_reasons(attached, window)
    records = attached[reasons.isna()].reset_index(drop=True)

    if window is None:
        limits.append('no window definition: participating hosts, dates, eligible methods and declared'
                      ' production mappings are not applied')

    if 'prediction_cluster_source' not in raw.columns:
        limits.append('the records have no prediction_cluster_source column, so validation-hardware rows'
                      ' cannot be identified from them')

    provenance = check_provenance(records)
    excluded = attached[reasons.notna()].dropna(subset=['us3_db', 'request_id'])
    joined, produced, has_outcome, coverage = reconcile(records, outcomes, attempts, pilot.key_set(excluded))
    awaiting = joined.awaiting_outcome

    bad_prediction = produced & ~(np.isfinite(joined.prediction_seconds.astype(float))
                                  & (joined.prediction_seconds.astype(float) > 0)
                                  & np.isfinite(joined.multiplier.astype(float)))

    if bad_prediction.any():
        extra.append(f'{int(bad_prediction.sum())} records say ok with no usable prediction or multiplier,'
                     ' and are excluded from the results')

    comparable = joined[produced & has_outcome & ~bad_prediction].reset_index(drop=True)
    usable, references = pilot.resolve_references(comparable)

    if usable.day.isna().any():
        extra.append(f'{int(usable.day.isna().sum())} comparable rows have no usable date, so they cannot be'
                     ' resampled by day and are excluded from the results')
        usable = usable[usable.day.notna()].reset_index(drop=True)

    references['rows_with_unbounded_formula_among_all_records'] = int(
        (joined.formula_reference_seconds.astype(float) >= pilot.UNBOUNDED_SECONDS).sum())

    if references['rows_excluded_unbounded_without_maxwall']:
        extra.append(f"{references['rows_excluded_unbounded_without_maxwall']} comparable rows have an effectively"
                     ' unbounded formula reference and no maxwall reference, and are excluded from the comparison')

    if references['rows_excluded_other_unusable_reference']:
        extra.append(f"{references['rows_excluded_other_unusable_reference']} comparable rows have no usable"
                     ' reference and are excluded from the comparison')

    if references['rows_compared_against_maxwall'] and references['rows_compared_against_live_formula']:
        limits.append('some rows compare against maxwall and others against the live formula, which can be three'
                      ' times larger, so ratios mix two references')
    elif references['rows_compared_against_live_formula']:
        limits.append('no row records maxwall_reference_seconds, so the formula comparison uses the live formula,'
                      ' not the formula k was fitted against')

    report = dict(
        window=dict(
            first_decision=str(records.decided_at.min()),
            last_decision=str(records.decided_at.max()),
            days=int(records.day.nunique()),
            families=sorted(records.get('family', pd.Series(dtype=str)).dropna().unique().tolist()),
            destinations=sorted(records.get('destination', pd.Series(dtype=str)).dropna().unique().tolist()),
        ),
        primary_arm='candidate',
        secondary_arm='gated',
        exclusions=pilot.exclusion_summary(attached, reasons),
        provenance=provenance,
        coverage=coverage,
        coverage_by_family_and_destination=pilot.coverage_table(joined, produced, has_outcome, awaiting),
        unavailable=failures_by_reason(records),
        overhead=overhead(records),
        references=references,
    )

    when = utc_time(as_of).timestamp() if as_of else (
        float(records.event_epoch.max()) if len(records) else None)
    report['unresolved'] = dict(
        as_of=str(pd.Timestamp(when, unit='s', tz='UTC')) if when else None,
        as_of_source='given' if as_of else 'latest record, because no as-of time was given',
        by_family=pilot.unresolved_by_family_and_age(joined[awaiting], when) if when else {},
    )
    report['unresolved']['note'] = ('unresolved jobs are likely long, so completed-job results can understate'
                                    ' the long tail' if int(awaiting.sum()) else 'no unresolved job')

    # Results stay on the standard population, with custom-grid 2DSA reported apart.
    primary = usable

    if requests is not None:
        report['submissions_without_a_record'] = pilot.submissions_without_record(
            requests, pilot.key_set(attached.dropna(subset=['us3_db', 'request_id'])), window)
        groups = usable.method.map(pilot.method_group) if len(usable) else pd.Series(dtype=object)
        primary = usable[groups.eq('standard')].reset_index(drop=True)
        custom = usable[groups.eq('custom_grid')].reset_index(drop=True)
        report['policy_custom_grid_2dsa'] = policy_or_note(custom)
        report['policy_custom_grid_2dsa']['note_on_scope'] = 'reported separately; not an extension of the historical result'
        report['population_counts'] = {str(k): int(v) for k, v in groups.value_counts().items()}
        report['population_counts_note'] = 'only standard rows enter policy; other_variant and unknown rows enter no result'

        if groups.eq('unknown').any():
            extra.append(f"{int(groups.eq('unknown').sum())} comparable records have no method in the requests"
                         ' file, so they enter no result')

        if len(usable):
            mismatch = (usable.family_recorded.notna() & usable.method.notna()
                        & (usable.family_recorded != usable.method.map(pilot.family_of_method)))

            if mismatch.any():
                extra.append(f'{int(mismatch.sum())} comparable records name a family their request'
                             ' method does not belong to')

        if 'submitter' in usable and usable.submitter.isna().any():
            limits.append(f'{int(usable.submitter.isna().sum())} comparable records have no submitting user,'
                          ' so Last-2 falls back to the formula for them')

        # Only test and validation jobs leave the history; the rest still happened.
        removed = attached[reasons.isin(pilot.REMOVED_FROM_HISTORY)].dropna(subset=['us3_db', 'request_id'])
        history = requests[~requests.us3_db.map(pilot.is_test_database)
                           & ~pilot.has_key_in(requests, pilot.key_set(removed))]

        report['end_times_suspect'] = pilot.end_time_check(requests)

        if report['end_times_suspect']:
            extra.append('end times are out of line with submit times and runtimes in'
                         f" {sorted(report['end_times_suspect'])}, which suggests a time zone was not converted,"
                         ' so a running job can count as finished in Last-2 history there')

    if requests is not None and thresholds is not None and len(primary):
        primary = add_last2(primary, history, thresholds)
        report['last2'] = last2_block(primary, thresholds)
    elif requests is None or thresholds is None:
        limits.append('Last-2 needs both the requests file and calibrated multipliers from the thresholds file,'
                      ' so it is not computed')

    if primary.empty:
        report['policy'] = dict(
            comparable=0,
            note='no record has both a prediction and an outcome, so no policy comparison is possible',
        )
    else:
        report['policy'] = policy_block(primary)
        report['policy_by_family'] = by_family(primary)
        report['policy_by_family_and_cluster'] = by_family_and(primary, 'destination') if 'destination' in primary else {}
        report['policy_by_family_and_period'] = by_family_and(primary, 'period')
        report['historical_criteria'] = historical_criteria(primary)

    report['live_cap_versus_maxwall'] = live_cap_versus_maxwall(primary)
    report['sensitivity'] = {}

    if requests is not None:
        report['late_rows'] = pilot.late_summary(joined)

        if report['late_rows']['databases_with_a_whole_hour_offset']:
            extra.append('decided_at and submit time differ by a whole number of hours in'
                         f" {sorted(report['late_rows']['databases_with_a_whole_hour_offset'])},"
                         ' which suggests a time zone was not converted, so late rows there are unreliable')

        if len(primary):
            _, late = pilot.late_rows(primary)
            kept = primary[~late.fillna(False)].reset_index(drop=True)
            report['sensitivity']['excluding_late_rows'] = dict(
                rows_removed=int(late.sum()),
                policy=policy_or_note(kept),
                policy_by_family=by_family(kept) if len(kept) else {},
            )

    if thresholds is not None:
        extra.extend(threshold_problems(thresholds, window, records))
        waiting = joined[awaiting]

        if 'method_group' in waiting:
            waiting = waiting[waiting.method_group.eq('standard')]

        first = utc_time(window['start']).timestamp() // pilot.DAY if (window or {}).get('start') else None
        ends = [utc_time(t).timestamp() for t in (as_of, (window or {}).get('end')) if t]
        last = (min(ends) - 1) // pilot.DAY if ends else None
        report['drift'] = pilot.drift_report(primary, thresholds, waiting, first, last) if len(primary) else {}
    else:
        limits.append('no thresholds file: drift is not computed')

    if historical is not None:
        stored = records[records.status.isin(PRODUCED)]

        # History holds standard jobs, so only standard rows can be compared with it.
        if 'method' in stored:
            standard = stored.method.map(pilot.method_group).eq('standard')
            report['stored_inputs_rows_left_out'] = int((~standard).sum())
            stored = stored[standard]

        report['stored_inputs_vs_historical'] = pilot.compare_inputs(stored, historical)
    else:
        limits.append('no historical inputs file: stored inputs are not compared with history')

    if z_levels and not artifacts_path:
        raise ValueError('--z-levels requires --artifacts')
    if artifacts_path:
        from .export_advisory import score_serialised
        artifacts = load_artifacts(artifacts_path)
        if z_levels:
            from . import z_levels as policies
            body = policies.FROZEN.read_bytes()
            amendment = policies.AMENDMENT.read_bytes()
            qualified = json.loads(amendment)
            block = policies.report(primary, artifacts, json.loads(body), qualified)
            block['amendment_sha256'] = hashlib.sha256(amendment).hexdigest()
            block['qualified_k_by_family'] = {
                t['family']: [b['effective_k'] for b in t['bands']] for t in qualified['artifacts'].values()}
            block['qualified_k_note'] = 'null uses the incumbent reference'
            block['freeze_sha256'] = hashlib.sha256(body).hexdigest()
            report['z_levels'] = block
        report['reproduction'] = pilot.reproduce(raw, artifacts, score_serialised)
        extra.extend(pilot.reproduction_problems(report['reproduction']))
    else:
        limits.append('no artifacts directory: stored records are not rescored, so reproduction is not checked')

    report['limits'] = limits
    report['problems'] = problems(provenance, coverage, extra)

    data.write_json(out / 'readout.json', report)

    return report


def utc_time(value):
    time = pd.Timestamp(value)

    return time.tz_localize('UTC') if time.tzinfo is None else time


def threshold_problems(thresholds, window, records):
    """Thresholds must predate the window and describe the models that made the records."""
    found = []
    fixed = thresholds.get('fixed_at')
    opened = (window or {}).get('start') or (records.decided_at.min() if len(records) else None)

    if not fixed:
        found.append('the thresholds file does not say when it was fixed')
    elif opened is not None and utc_time(fixed) >= utc_time(opened):
        found.append(f'the thresholds were fixed at {fixed}, not before the window opened at {opened}')

    for family, artifacts in check_provenance(records)['artifacts_by_family'].items():
        expected = thresholds.get('families', {}).get(family, {}).get('artifact_sha256')

        if expected and any(a != expected for a in artifacts):
            found.append(f'{family} thresholds come from a different artifact than the records')

    return found


def main(argv=None):
    parser = argparse.ArgumentParser(description="Read out the advisory pilot's records.")
    parser.add_argument('--records', required=True, type=Path, help='dump of gfac.runtime_prediction')
    parser.add_argument('--outcomes', required=True, type=Path,
                        help='us3_db, request_id, cpu_time, CPUCount per attempt')
    parser.add_argument('--out', required=True, type=Path, help='directory for readout.json')
    parser.add_argument('--attempts', type=int, default=None,
                        help='eligible submissions the window saw; omit and coverage against attempts is unknown')
    parser.add_argument('--requests', type=Path, default=None,
                        help='one row per job with method, submitterGUID, UTC times, cpu_time, queue_status')
    parser.add_argument('--thresholds', type=Path, default=None, help='from readout_calibration')
    parser.add_argument('--window', type=Path, default=None, help='what was recorded before the window opened')
    parser.add_argument('--historical-inputs', type=Path, default=None, help='from readout_calibration')
    parser.add_argument('--as-of', default=None, help='UTC time unresolved ages are measured at')
    parser.add_argument('--artifacts', type=Path, default=None,
                        help='directory of every artifact installed during the window, to rescore the records')
    parser.add_argument('--z-levels', action='store_true', help='compare the frozen December z policies; requires --artifacts')
    args = parser.parse_args(argv)
    if args.z_levels and not args.artifacts:
        parser.error('--z-levels requires --artifacts')

    report = readout(args.records, args.outcomes, args.out, args.attempts, args.requests,
                     args.thresholds, args.window, args.historical_inputs, args.as_of, args.artifacts, args.z_levels)
    print(json.dumps(report, indent=1, default=str))

    # A coverage gap is a result to report; these are reasons the numbers above
    # cannot be trusted at all, so they fail the run instead.
    for limit in report['limits']:
        print('limit: ' + limit, file=sys.stderr)

    if report['problems']:
        print('\n'.join('problem: ' + p for p in report['problems']), file=sys.stderr)
        return 1

    return 0


if __name__ == '__main__':
    sys.exit(main())
