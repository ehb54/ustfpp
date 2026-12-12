"""Pilot population rules, Last-2, drift and stored-input checks used by readout_advisory.

Every function here takes frames and returns numbers, so each can be tested by hand.
"""
import json
import re

import numpy as np
import pandas as pd
from scipy.stats import beta, binom

from .policy import minute

#: LIMS writes 999999 minutes when usemaxtime is set with maxtime 0.
UNBOUNDED_SECONDS = 59_999_940

#: Longer than the 1200 s dispatch submit lease and the 3600 s sbatch timeout ceiling.
LATE_SECONDS = 3600

ROLLING_DAYS = 30
DRIFT_LEVEL = 0.95
DAY = 86400

#: The freeze's limit on ordinary clock drift.
END_SKEW_SECONDS = 1800

#: The exclusion reasons that mean a job was not real work, so it cannot be Last-2 history.
REMOVED_FROM_HISTORY = ('test_database', 'validation_destination', 'configured_mapping_not_declared')

#: The databases the freeze excluded as test, training or demo copies, plus a dev stack.
TEST_DATABASES = frozenset(name.lower() for name in (
    'CCH_test', 'AUCCANADA_test', 'Workshop', 'AUC2017', 'US3_DEMO', 'bitfusion', 'dev'))

#: Enum values with no stated place in the proposal's populations.
OTHER_VARIANTS = ('2DSA_MW', 'GA_MW', 'GA_SC')

AGE_BUCKETS = ((0, 1, 'under_1_day'), (1, 7, '1_to_7_days'), (7, 14, '7_to_14_days'),
               (14, 30, '14_to_30_days'), (30, np.inf, '30_days_or_more'))


# --- keys and duplicates ------------------------------------------------------

def split_duplicate_keys(frame):
    """Rows with a unique key, rows sharing a key, and rows with no usable key."""
    keyed = frame.us3_db.notna() & frame.request_id.notna()
    repeated = keyed & frame.duplicated(['us3_db', 'request_id'], keep=False)

    return frame[keyed & ~repeated], frame[repeated], frame[~keyed]


def key_set(frame):
    return set(map(tuple, frame[['us3_db', 'request_id']].to_numpy()))


def has_key_in(frame, keys):
    """Boolean mask of rows whose key is in keys."""
    return pd.Series([tuple(k) in keys for k in frame[['us3_db', 'request_id']].to_numpy()],
                     index=frame.index, dtype=bool)


# --- methods ------------------------------------------------------------------

def normalize_method(method):
    """The request's method with one spelling, since 2DSA-CG and 2DSA_CG both occur."""
    if method is None or (isinstance(method, float) and np.isnan(method)):
        return None

    text = str(method).strip().upper().replace('-', '_')

    return text or None


def family_of_method(method):
    """The advisor's anchored prefix rule, so DMGA belongs to no family."""
    text = normalize_method(method)

    if text is None:
        return None

    return next((f for f in ('PCSA', '2DSA', 'GA') if text.startswith(f)), None)


def method_group(method):
    """Which reported population a request's method belongs to."""
    text = normalize_method(method)

    if text is None:
        return 'unknown'
    if text.startswith('2DSA_CG'):
        return 'custom_grid'
    if text.startswith(OTHER_VARIANTS):
        return 'other_variant'
    if family_of_method(text) is None:
        return 'unserved'

    return 'standard'


# --- times --------------------------------------------------------------------

def to_epoch(series):
    """UTC epoch seconds from epochs or UTC datetimes; a zero date becomes NaN."""
    numeric = pd.to_numeric(series, errors='coerce')
    parsed = pd.to_datetime(series.where(numeric.isna()), errors='coerce', utc=True)
    epoch = numeric.astype(float)
    known = parsed.notna()
    epoch[known] = parsed[known].map(lambda t: t.timestamp())

    return epoch.where(epoch > 0)


def period_of(epoch):
    """Calendar month in UTC, as 2027-01."""
    return pd.to_datetime(epoch, unit='s', utc=True).dt.strftime('%Y-%m')


# --- requests -----------------------------------------------------------------

def read_requests(path):
    """One row per job: HPCAnalysisRequest joined to HPCAnalysisResult, times already in UTC."""
    q = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False, na_values=['NULL', ''])
    q = q.rename(columns={'submitterGUID': 'submitter', 'submitter_hash': 'submitter',
                          'submitTime': 'submit_time', 'endTime': 'end_time',
                          'CPUTime': 'cpu_time', 'clusterName': 'cluster_name',
                          'queueStatus': 'queue_status'})
    missing = [c for c in ('us3_db', 'request_id', 'method', 'submitter', 'submit_time')
               if c not in q.columns]

    if missing:
        raise SystemExit(f'requests are missing required columns: {missing}')

    q['request_id'] = pd.to_numeric(q.request_id, errors='coerce')
    q['submit_epoch'] = to_epoch(q.submit_time)
    q['end_epoch'] = to_epoch(q.end_time) if 'end_time' in q else np.nan
    q['cpu_time'] = pd.to_numeric(q.cpu_time, errors='coerce') if 'cpu_time' in q else np.nan
    q['completed'] = completed_flag(q)
    q['family'] = q.method.map(family_of_method)
    q['method_group'] = q.method.map(method_group)

    return q


def completed_flag(frame):
    """True for a finished job; with no status column, finished is decided by the times."""
    if 'queue_status' in frame:
        return frame.queue_status.astype(str).str.lower().eq('completed')

    if 'result_completed' in frame:
        return pd.to_numeric(frame.result_completed, errors='coerce').eq(1)

    return pd.Series(True, index=frame.index)


# --- exclusions ---------------------------------------------------------------

def is_test_database(name):
    return re.sub(r'^uslims3_', '', str(name), flags=re.I).lower() in TEST_DATABASES


def exclusion_reasons(records, window=None):
    """The first reason each row leaves the pilot population, or None for a row that stays."""
    window = window or {}
    reasons = pd.Series([None] * len(records), index=records.index, dtype=object)

    def mark(mask, reason):
        reasons[reasons.isna() & mask.fillna(False).astype(bool)] = reason

    database = records.us3_db.astype(str)
    destination = records.destination.astype(str) if 'destination' in records \
        else pd.Series('', index=records.index)

    mark(database.map(is_test_database), 'test_database')

    if window.get('participating_us3_db'):
        mark(~database.isin(window['participating_us3_db']), 'database_not_participating')

    if window.get('participating_destinations'):
        mark(~destination.isin(window['participating_destinations']), 'destination_not_participating')

    if window.get('validation_destinations'):
        mark(destination.isin(window['validation_destinations']), 'validation_destination')

    if 'prediction_cluster_source' in records:
        source = records.prediction_cluster_source
        mark(source.isna(), 'no_cluster_source')
        # A configured identity is a validation mapping unless declared as production.
        declared = destination.isin(window.get('production_mapped_destinations', []))
        mark(source.eq('configured') & ~declared, 'configured_mapping_not_declared')

    if window.get('start') or window.get('end'):
        when = records.event_epoch if 'event_epoch' in records else to_epoch(records.decided_at)

        if window.get('start'):
            mark(when < pd.Timestamp(window['start'], tz='UTC').timestamp(), 'outside_window')
        if window.get('end'):
            mark(when >= pd.Timestamp(window['end'], tz='UTC').timestamp(), 'outside_window')

    if 'method' in records:
        mark(records.method.map(method_group).eq('unserved'), 'unserved_method')

        if window.get('eligible_methods'):
            eligible = {normalize_method(m) for m in window['eligible_methods']}
            known = records.method.notna()
            mark(known & ~records.method.map(normalize_method).isin(eligible), 'ineligible_method')

    # With no method joined, DMGA is still named in the adapter's reason.
    if 'reason' in records:
        mark(records.reason.astype(str).str.upper().str.startswith("METHOD 'DMGA"), 'unserved_method')

    return reasons


def exclusion_summary(records, reasons):
    """Excluded rows counted by reason and by family and destination."""
    gone = records[reasons.notna()]
    by_place = {}

    if len(gone):
        family = gone.get('family', pd.Series(index=gone.index, dtype=object)).fillna('(unrecorded)')
        place = gone.get('destination', pd.Series(index=gone.index, dtype=object)).fillna('(unrecorded)')
        by_place = {f'{f} / {d}': int(n) for (f, d), n in gone.groupby([family, place]).size().items()}

    return dict(
        rows_read=int(len(records)),
        rows_excluded=int(len(gone)),
        by_reason={str(k): int(v) for k, v in reasons.dropna().value_counts().items()},
        by_family_and_destination=by_place,
    )


# --- references ---------------------------------------------------------------

def resolve_references(frame):
    """Attach the formula comparison's reference: unscaled maxwall when recorded, else the live cap."""
    out = frame.copy()
    live = out.formula_reference_seconds.astype(float).to_numpy()

    if 'maxwall_reference_seconds' in out:
        fitted = pd.to_numeric(out.maxwall_reference_seconds, errors='coerce').to_numpy(float)
    else:
        fitted = np.full(len(out), np.nan)

    has_fitted = np.isfinite(fitted) & (fitted > 0)
    unbounded_live = np.isfinite(live) & (live >= UNBOUNDED_SECONDS)
    chosen = np.where(has_fitted, fitted, live)
    usable = np.isfinite(chosen) & (chosen > 0) & (chosen < UNBOUNDED_SECONDS)

    out['maxwall_seconds'] = np.where(has_fitted, fitted, np.nan)
    out['comparison_reference'] = chosen
    out['reference_basis'] = np.where(has_fitted, 'maxwall', 'live_formula')

    kept = chosen[usable]

    summary = dict(
        rows=int(len(out)),
        rows_compared_against_maxwall=int((usable & has_fitted).sum()),
        rows_compared_against_live_formula=int((usable & ~has_fitted).sum()),
        unbounded_threshold_seconds=UNBOUNDED_SECONDS,
        rows_with_unbounded_formula=int(unbounded_live.sum()),
        unbounded_formula_rows_kept_on_maxwall=int((unbounded_live & usable & has_fitted).sum()),
        rows_excluded_unbounded_without_maxwall=int((unbounded_live & ~has_fitted).sum()),
        rows_excluded_other_unusable_reference=int((~usable & ~(unbounded_live & ~has_fitted)).sum()),
        largest_single_reference_share=float(kept.max() / kept.sum()) if len(kept) else None,
    )

    return out[usable].reset_index(drop=True), summary


# --- late records -------------------------------------------------------------

def late_rows(frame):
    """Decision minus submission, with rows beyond LATE_SECONDS flagged."""
    decided = (frame.decided_at - pd.Timestamp('1970-01-01', tz='UTC')).dt.total_seconds()
    lag = decided - frame.submit_epoch

    return lag, lag > LATE_SECONDS


def late_summary(frame):
    """Late rows counted, plus the signs that a clock zone was not converted."""
    lag, late = late_rows(frame)
    suspect = {}

    for database, values in lag.groupby(frame.us3_db):
        values = values.dropna()

        if len(values) >= 5:
            median = float(values.median())
            hours = round(median / 3600)

            if hours != 0 and abs(median - hours * 3600) <= 300:
                suspect[str(database)] = median

    end = frame.get('end_epoch', pd.Series(np.nan, index=frame.index))

    return dict(
        threshold_seconds=LATE_SECONDS,
        rows_with_both_times=int(lag.notna().sum()),
        rows_without_a_submit_time=int(lag.isna().sum()),
        late=int(late.sum()),
        decided_before_submission=int((lag < 0).sum()),
        decided_after_the_job_ended=int((lag.notna() & end.notna() & (lag + frame.submit_epoch > end)).sum()),
        databases_with_a_whole_hour_offset=suspect,
    )


def end_time_check(requests, least_rows=5, least_share=0.05):
    """Databases whose end times cannot follow their submit times and runtimes, per clock-zone signs."""
    done = requests[requests.completed.astype(bool) & requests.end_epoch.notna() & requests.submit_epoch.notna()]
    gap = done.end_epoch - done.submit_epoch - done.cpu_time.fillna(0)
    out = {}

    for database, values in gap.groupby(done.us3_db):
        if len(values) < least_rows:
            continue

        behind = values[values < -END_SKEW_SECONDS]
        low = float(values.quantile(0.05))
        entry = dict(rows=int(len(values)))

        # A job cannot end before submission plus its runtime, so this reads a running job as finished.
        if len(behind) / len(values) >= least_share:
            entry.update(rows_behind=int(len(behind)), median_gap_seconds=float(behind.median()))

        # Even the shortest waits sitting at a whole number of hours point to an offset the other way.
        if low >= END_SKEW_SECONDS and abs(low - round(low / 3600) * 3600) <= 300:
            entry['low_gap_seconds'] = low

        if len(entry) > 1:
            out[str(database)] = entry

    return out


# --- Last-2 -------------------------------------------------------------------

def last2_predictions(targets, history):
    """Mean runtime of the same user's two latest jobs in the family that ended before submission."""
    done = history[history.completed.astype(bool) & history.end_epoch.notna()
                   & (history.cpu_time > 0) & history.submitter.notna() & history.family.notna()]
    done = done.sort_values(['end_epoch', 'request_id'])
    groups = {key: (rows.end_epoch.to_numpy(float), rows.cpu_time.to_numpy(float),
                    rows.request_id.to_numpy(float))
              for key, rows in done.groupby(['us3_db', 'submitter', 'family'], sort=False)}
    predictions = np.full(len(targets), np.nan)
    columns = zip(targets.us3_db, targets.submitter, targets.family, targets.submit_epoch,
                  targets.request_id)

    for i, (database, user, family, submitted, request) in enumerate(columns):
        found = groups.get((database, user, family))

        if found is None or not np.isfinite(submitted):
            continue

        # Strict, so a job ending at the moment of submission was not yet known.
        stop = np.searchsorted(found[0], submitted, side='left')
        earlier = found[1][max(0, stop - 3):stop][found[2][max(0, stop - 3):stop] != request]

        if len(earlier) >= 2:
            predictions[i] = earlier[-2:].mean()

    return predictions


def last2_allowances(predictions, multipliers, reference):
    """Same rule as the learned arm; no Last-2 prediction or no multiplier means the formula."""
    predictions, multipliers, reference = (np.asarray(v, float)
                                           for v in (predictions, multipliers, reference))
    usable = np.isfinite(predictions) & np.isfinite(multipliers)
    allowance = reference.copy()
    allowance[usable] = minute(np.minimum(multipliers[usable] * predictions[usable], reference[usable]))

    return allowance


def calibrate_last2(y, predictions, reference, accepted=None):
    """The family's calibration rule applied to Last-2; None when the rule has too few jobs."""
    from .export_advisory import feasible_multiplier

    y, predictions, reference = (np.asarray(v, float) for v in (y, predictions, reference))
    mask = np.isfinite(predictions) & np.isfinite(reference) & (reference > 0)

    if accepted is not None:
        mask &= np.asarray(accepted, bool)

    return feasible_multiplier(y, predictions, reference, mask)


# --- intervals and readings ----------------------------------------------------

def exact_interval(k, n, level=0.95):
    """Two-sided Clopper-Pearson interval on a rate."""
    if n == 0:
        return None

    tail = (1 - level) / 2
    lo = 0.0 if k == 0 else float(beta.ppf(tail, k, n - k + 1))
    hi = 1.0 if k >= n else float(beta.ppf(1 - tail, k + 1, n - k))

    return dict(lo=lo, hi=hi, level=level)


def interval_reading(interval, null):
    """Which side of the null an interval lies on; touching the null is unresolved."""
    if interval is None:
        return 'unresolved'
    if interval['hi'] < null:
        return 'lower'
    if interval['lo'] > null:
        return 'higher'

    return 'unresolved'


def joint_reading(allowance, shortfall, rerun):
    """The proposal's joint reading of one arm against another; no margin is defined, so none is used."""
    if allowance is None or shortfall is None or rerun is None:
        return 'unresolved'

    a, s, w = (interval_reading(allowance, 1.0), interval_reading(shortfall, 0.0),
               interval_reading(rerun, 0.0))
    not_worse = shortfall['hi'] <= 0 and rerun['hi'] <= 0
    not_better = shortfall['lo'] >= 0 and rerun['lo'] >= 0

    if a == 'lower' and (s == 'higher' or w == 'higher'):
        return 'trade-off'
    if a == 'higher' and (s == 'lower' or w == 'lower'):
        return 'trade-off'
    if (a == 'lower' and not_worse) or (s == 'lower' and allowance['hi'] <= 1 and rerun['hi'] <= 0):
        return 'favors this arm'
    if (a == 'higher' and not_better) or (s == 'higher' and allowance['lo'] >= 1 and rerun['lo'] >= 0):
        return 'favors the comparison arm'

    return 'unresolved'


# --- coverage and unresolved ---------------------------------------------------

def coverage_table(joined, produced, has_outcome, awaiting):
    """Every record counted by family and destination."""
    family = joined.get('family', pd.Series(index=joined.index, dtype=object)).fillna('(unrecorded)')
    place = joined.get('destination', pd.Series(index=joined.index, dtype=object)).fillna('(unrecorded)')
    rows = []

    for (f, d), index in joined.groupby([family, place]).groups.items():
        p, h, w = produced.loc[index], has_outcome.loc[index], awaiting.loc[index]

        rows.append(dict(
            family=str(f), destination=str(d), records=int(len(index)),
            with_a_prediction=int(p.sum()),
            without_a_prediction=int((~p).sum()),
            comparable=int((p & h).sum()),
            awaiting_an_outcome=int(w.sum()),
            without_a_usable_outcome=int((p & ~h & ~w).sum()),
            prediction_share=float(p.mean()),
            by_status={str(k): int(v) for k, v in joined.status.loc[index].value_counts().items()},
        ))

    return rows


def submissions_without_record(requests, record_keys, window=None):
    """Eligible requests in the window with no record, by family and requested cluster."""
    window = window or {}
    q = requests[requests.method_group.isin(['standard', 'custom_grid'])
                 & ~requests.us3_db.map(is_test_database)]

    if window.get('start'):
        q = q[q.submit_epoch >= pd.Timestamp(window['start'], tz='UTC').timestamp()]
    if window.get('end'):
        q = q[q.submit_epoch < pd.Timestamp(window['end'], tz='UTC').timestamp()]
    if window.get('participating_us3_db'):
        q = q[q.us3_db.isin(window['participating_us3_db'])]
    if window.get('eligible_methods'):
        q = q[q.method.map(normalize_method).isin({normalize_method(m) for m in window['eligible_methods']})]
    # The requested cluster stands in for the destination, which only a record holds.
    if 'cluster_name' in q and window.get('participating_destinations'):
        q = q[q.cluster_name.isin(window['participating_destinations'])]
    if 'cluster_name' in q and window.get('validation_destinations'):
        q = q[~q.cluster_name.isin(window['validation_destinations'])]

    missing = q[~has_key_in(q, record_keys)] if len(q) else q
    place = missing.get('cluster_name', pd.Series(index=missing.index, dtype=object)).fillna('(unrecorded)')

    return dict(
        eligible_requests=int(len(q)),
        without_a_record=int(len(missing)),
        by_family_and_requested_cluster={
            f'{f} / {c}': int(n) for (f, c), n in missing.groupby([missing.family, place]).size().items()},
    )


def unresolved_by_family_and_age(frame, as_of):
    """Jobs with a prediction and no outcome yet, counted by family and age at as_of."""
    if frame.empty:
        return {}

    age = (as_of - frame.event_epoch) / DAY
    out = {}

    for family, ages in age.groupby(frame.family.fillna('(unrecorded)')):
        known = ages.dropna()
        buckets = {name: int(((known >= lo) & (known < hi)).sum()) for lo, hi, name in AGE_BUCKETS}

        # A submit time later than as_of is still under one day old here.
        buckets['under_1_day'] += int((known < 0).sum())
        out[str(family)] = dict(
            jobs=int(len(ages)),
            age_unknown=int(ages.isna().sum()),
            median_age_days=float(known.median()) if len(known) else None,
            oldest_age_days=float(known.max()) if len(known) else None,
            by_age=buckets,
        )

    return out


# --- drift --------------------------------------------------------------------

def exceedance_bound(calibration_rate, jobs, level=DRIFT_LEVEL):
    """Upper binomial bound of the calibration rate for a window of this many jobs."""
    return float(binom.ppf(level, jobs, calibration_rate) / jobs)


def rolling_windows(epochs, first_day=None, last_day=None, days=ROLLING_DAYS):
    """Complete trailing windows as (last UTC day index, row mask), stepped daily."""
    epochs = np.asarray(epochs, float)
    index = np.floor(epochs / DAY)
    known = index[np.isfinite(index)]

    if len(known) == 0 and (first_day is None or last_day is None):
        return []

    first = known.min() if first_day is None else first_day
    last = known.max() if last_day is None else last_day

    return [(end, (index > end - days) & (index <= end))
            for end in np.arange(first + days - 1, last + 1)]


def median_absolute_log_error(y, prediction):
    return float(np.median(np.abs(np.log10(prediction / y))))


def drift_thresholds(submit_epoch, y, prediction, multiplier, reference, first_day=None, last_day=None):
    """One family's thresholds from its calibration period."""
    submit_epoch, y, prediction, reference = (np.asarray(v, float)
                                              for v in (submit_epoch, y, prediction, reference))
    over = y > minute(np.minimum(multiplier * prediction, reference))
    values = [median_absolute_log_error(y[m], prediction[m])
              for _, m in rolling_windows(submit_epoch, first_day, last_day) if m.any()]

    return dict(
        calibration_jobs=int(len(y)),
        calibration_exceedances=int(over.sum()),
        exceedance_rate=float(over.mean()),
        rolling_windows=len(values),
        median_absolute_log_error_p95=float(np.percentile(values, 95)) if values else None,
    )


def drift_report(frame, thresholds, waiting=None, first_day=None, last_day=None):
    """Each family's complete rolling windows against thresholds fixed in advance."""
    out = {}
    families = thresholds.get('families', {})

    for family, rows in frame.groupby('family'):
        limit = families.get(family)

        if limit is None:
            out[str(family)] = dict(note='no calibration thresholds for this family')
            continue

        y = rows.cpu_time.to_numpy(float)
        prediction = rows.prediction_seconds.to_numpy(float)
        over = y > minute(np.minimum(rows.multiplier.to_numpy(float) * prediction,
                                     rows.comparison_reference.to_numpy(float)))
        place = rows.destination.fillna('(unrecorded)').to_numpy() if 'destination' in rows \
            else np.array(['(unrecorded)'] * len(rows))
        pending = (np.array([]) if waiting is None or waiting.empty
                   else waiting[waiting.family.eq(family)].event_epoch.to_numpy(float))
        windows = []

        for end, mask in rolling_windows(rows.event_epoch, first_day, last_day):
            jobs = int(mask.sum())

            if jobs == 0:
                continue

            count = int(over[mask].sum())
            bound = exceedance_bound(limit['exceedance_rate'], jobs)
            error = median_absolute_log_error(y[mask], prediction[mask])
            error_limit = limit.get('median_absolute_log_error_p95')
            days = np.floor(pending / DAY)
            window = dict(
                last_day=str(pd.Timestamp(end * DAY, unit='s', tz='UTC').date()),
                jobs=jobs,
                unresolved_jobs=int(((days > end - ROLLING_DAYS) & (days <= end)).sum()),
                exceedances=count,
                exceedance_rate=count / jobs,
                exceedance_bound=bound,
                exceedance_flag=count / jobs > bound,
                median_absolute_log_error=error,
                median_absolute_log_error_threshold=error_limit,
                error_flag=error_limit is not None and error > error_limit,
            )

            if window['exceedance_flag'] or window['error_flag']:
                window['by_cluster'] = {
                    str(c): dict(jobs=int((place[mask] == c).sum()),
                                 exceedances=int(over[mask][place[mask] == c].sum()),
                                 median_absolute_log_error=median_absolute_log_error(
                                     y[mask][place[mask] == c], prediction[mask][place[mask] == c]))
                    for c in np.unique(place[mask])}

            windows.append(window)

        out[str(family)] = dict(
            windows=windows,
            flagged_windows=sum(w['exceedance_flag'] or w['error_flag'] for w in windows),
            note='complete 30-day windows only' if windows else 'no complete 30-day window has a job',
        )

    return out


# --- stored inputs ------------------------------------------------------------

def parse_features(rows):
    """The stored vectors as a frame, and how many rows could not be parsed."""
    parsed, bad = [], 0

    for text in rows.get('features', pd.Series(dtype=object)):
        try:
            value = json.loads(text)
        except (TypeError, ValueError):
            value = None

        if isinstance(value, dict):
            parsed.append(value)
        else:
            bad += 1

    return pd.DataFrame(parsed), bad


# --- reproduction -------------------------------------------------------------

#: The PHP evaluator's gate band, in standard deviations.
GATE_SIGMA = 3.0

#: Recorded and recomputed predictions agree within this relative difference.
REPRODUCTION_TOLERANCE = 1e-9


def gate_accepts(spec, features):
    """The artifact's gate on one stored vector: an absent value takes the gate's median."""
    gate = spec['gate']
    for name, median, mean, sd in zip(gate['columns'], gate['median'], gate['mean'], gate['sd']):
        if float(sd) <= 0.0:
            continue
        value = features.get(name)
        value = float(median) if value is None else float(value)
        if abs((value - float(mean)) / float(sd)) > GATE_SIGMA:
            return False
    return True


def candidate_allowance(k, prediction, reference):
    """runtime_model::allowance_seconds(): multiplied, capped, rounded up to minutes, at least one."""
    if reference is None or not np.isfinite(reference):
        return np.nan
    return float(max(60.0, np.ceil(min(k * prediction, reference) / 60.0) * 60.0))


def reproduce(records, artifacts, score):
    """
    Rescore every ok row from its stored vector and the artifact its hash names.

    artifacts maps sha256 to the parsed artifact; score(spec, frame) is the
    exporter's serialised scorer. The allowance is recomputed from the recorded
    prediction so a rounding edge cannot be mistaken for a scoring difference.
    """
    ok = records[records.status.eq('ok') & records.prediction_seconds.notna()]
    counts = dict(rows=0, without_artifact=0, unparsed_features=0,
                  prediction_agrees=0, prediction_disagrees=0, gate_agrees=0, gate_disagrees=0,
                  multiplier_agrees=0, multiplier_disagrees=0, allowance_agrees=0, allowance_disagrees=0)
    worst = 0.0

    for row in ok.itertuples(index=False):
        spec = artifacts.get(str(row.artifact_sha256))
        if spec is None:
            counts['without_artifact'] += 1
            continue
        try:
            features = json.loads(row.features)
        except (TypeError, ValueError):
            features = None
        if not isinstance(features, dict):
            counts['unparsed_features'] += 1
            continue

        counts['rows'] += 1
        frame = pd.DataFrame([{name: features.get(name) for name in spec['names']}], dtype=float)
        predicted = float(score(spec, frame)[0])
        difference = abs(predicted - row.prediction_seconds) / max(abs(predicted), 1e-300)
        worst = max(worst, difference)
        counts['prediction_agrees' if difference <= REPRODUCTION_TOLERANCE else 'prediction_disagrees'] += 1

        gate = gate_accepts(spec, features)
        recorded_gate = None if pd.isna(row.gate_accepted) else bool(row.gate_accepted)
        counts['gate_agrees' if recorded_gate == gate else 'gate_disagrees'] += 1

        k = float(spec['k'])
        counts['multiplier_agrees' if np.isclose(row.multiplier, k) else 'multiplier_disagrees'] += 1

        allowance = candidate_allowance(k, row.prediction_seconds, row.formula_reference_seconds)
        same = (np.isnan(allowance) and pd.isna(row.allowance_seconds)) or np.isclose(row.allowance_seconds, allowance)
        counts['allowance_agrees' if same else 'allowance_disagrees'] += 1

    counts['largest_relative_prediction_difference'] = worst
    counts['tolerance'] = REPRODUCTION_TOLERANCE
    return counts


def reproduction_problems(result):
    """What in a reproduction result means the records do not reproduce the advice."""
    found = []
    if result['without_artifact']:
        found.append(f"{result['without_artifact']} ok rows name an artifact that is not in the archive,"
                     ' so they cannot be reproduced')
    for part in ('prediction', 'gate', 'multiplier', 'allowance'):
        if result[f'{part}_disagrees']:
            found.append(f"{result[f'{part}_disagrees']} rows do not reproduce their recorded {part}")
    if result['unparsed_features']:
        found.append(f"{result['unparsed_features']} ok rows have a feature vector that does not parse,"
                     ' so they cannot be reproduced')
    return found


def summarize_inputs(frame, categorical=()):
    """One family's historical inputs in the shape compare_inputs reads."""
    out = {}

    for name in frame.columns:
        values = pd.to_numeric(frame[name], errors='coerce')
        known = values.dropna()
        entry = dict(missing_share=float(values.isna().mean()), categorical=name in categorical)

        if len(known):
            entry.update(min=float(known.min()), p01=float(known.quantile(.01)),
                         median=float(known.median()), p99=float(known.quantile(.99)),
                         max=float(known.max()))

        if name in categorical:
            entry['codes'] = sorted(float(v) for v in known.unique())

        out[name] = entry

    return dict(jobs=int(len(frame)), inputs=out)


def compare_inputs(records, historical):
    """Stored feature vectors against each family's historical inputs, per input."""
    out = {}

    for family, rows in records.groupby('family'):
        reference = historical.get(family)

        if reference is None:
            out[str(family)] = dict(note='no historical inputs for this family')
            continue

        stored, bad = parse_features(rows)
        inputs = {}

        for name, past in reference['inputs'].items():
            if name not in stored:
                continue

            values = pd.to_numeric(stored[name], errors='coerce')
            known = values.dropna()
            entry = dict(
                stored_jobs=int(len(values)),
                stored_missing_share=float(values.isna().mean()),
                historical_missing_share=past['missing_share'],
                stored_median=float(known.median()) if len(known) else None,
                historical_median=past.get('median'),
            )

            if past.get('categorical'):
                entry['unseen_codes'] = sorted(set(float(v) for v in known.unique()) - set(past.get('codes', [])))
                entry['jobs_with_unseen_codes'] = int((~known.isin(past.get('codes', []))).sum())
            elif 'min' in past:
                entry['outside_historical_range'] = int(((known < past['min']) | (known > past['max'])).sum())
                entry['outside_p01_to_p99'] = int(((known < past['p01']) | (known > past['p99'])).sum())
            else:
                # An input never present historically has no range to fall inside.
                entry['outside_historical_range'] = int(len(known))

            inputs[name] = entry

        out[str(family)] = dict(
            stored_jobs=int(len(rows)),
            stored_vectors_unreadable=bad,
            historical_jobs=reference['jobs'],
            inputs_never_stored=sorted(set(reference['inputs']) - set(stored.columns)),
            inputs_not_in_history=sorted(set(stored.columns) - set(reference['inputs'])),
            inputs=inputs,
        )

    return out
