"""Historical fit and paired replay of the two December 2026 z-level policies."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data, z_qualification
from .export_advisory import feasible_multiplier, score_serialised
from .policy import minute

FAMILIES = ('2DSA', 'GA', 'PCSA')
EDGES = [1., 2., 3.]
FROZEN = data.PAPER / 'data' / 'z_levels_2026-12-12.json'

AMENDMENT = data.PAPER / 'data' / 'z_multiplier_amendment_2026-12-12.json'


def live_z(spec, vectors):
    """Only adapter-emitted names reach PHP, including in historical replay."""
    gate = spec['gate']
    supplied = vectors.reindex(columns=spec['names']).reindex(columns=gate['columns'])
    x = supplied.to_numpy(dtype=float)
    sd = np.asarray(gate['sd'])
    x = np.where(np.isnan(x), gate['median'], x)
    scaled = np.abs((x - gate['mean']) / np.where(sd > 0, sd, 1))
    return np.where(sd > 0, scaled, 0).max(axis=1)


def fit_table(z, pred, y, reference):
    # At a tie all rows enter simultaneously. Store only increases in the maximum.
    accepted = z <= EDGES[-1]
    errors = pd.Series(np.abs(y[accepted] - pred[accepted]), index=z[accepted])
    envelope = errors.groupby(level=0).max().cummax()
    changes = envelope[envelope.ne(envelope.shift())]
    bands = np.searchsorted(EDGES, z)
    multipliers = []
    counts = []
    for i in range(len(EDGES)):
        rows = bands == i
        counts.append(int(rows.sum()))
        multipliers.append(feasible_multiplier(y, pred, reference, rows))
    return dict(band_counts=counts, multipliers=multipliers,
                breakpoints=changes.index.tolist(), absolute_errors_seconds=changes.tolist())


def build(artifacts, amended=False):
    table = data.table()
    result = {}
    original = json.loads(FROZEN.read_bytes()) if amended else None
    for family in FAMILIES:
        body = (artifacts / f'runtime_{family}_ridge.json').read_bytes()
        spec = json.loads(body)
        if spec['family'] != family or spec['origin'] != data.END:
            raise ValueError(f'unexpected family or origin for {family}')
        cohort = data.with_reference(data.family(table, family), family)
        rows = cohort[cohort.submit_time.ge(spec['train_end']) & cohort.submit_time.lt(spec['origin'])
                      & cohort.endTime.lt(spec['origin']) & cohort.formula_seconds.gt(0)]
        digest = hashlib.sha256(body).hexdigest()
        inputs = (live_z(spec, rows), score_serialised(spec, rows),
                  rows.cpu_time.to_numpy(), rows.formula_seconds.to_numpy())
        if amended:
            old = original['artifacts'][digest]
            fitted = dict(bands=z_qualification.fit_bands(*inputs, EDGES, old['multipliers']))
        else:
            fitted = fit_table(*inputs)
        fitted.update(family=family, train_end=spec['train_end'], origin=spec['origin'],
                      calibration_jobs=len(rows),
                      reference_sha256=data.sha(data.RESULTS / 'reference' / f'formula_{family}.tsv'))
        result[digest] = fitted
    return dict(version=2 if amended else 1, table_content_sha256=data.EXPECTED['table.tsv.gz'],
                upper_edges=EDGES, artifacts=result)


def allowances(fitted, z, pred, reference):
    bands = np.searchsorted(EDGES, z)
    index = np.searchsorted(fitted['breakpoints'], z, side='right') - 1
    additive = reference.copy()
    supported = (bands < len(EDGES)) & (index >= 0)
    errors = np.array(fitted['absolute_errors_seconds'])
    additive[supported] = minute(np.minimum(reference[supported], pred[supported] + errors[index[supported]]))
    multiplied = reference.copy()
    for band, k in enumerate(fitted['multipliers']):
        if k is not None:
            mask = bands == band
            multiplied[mask] = minute(np.minimum(reference[mask], k * pred[mask]))
    return additive, multiplied


def report(frame, artifacts, frozen, amendment=None):
    """The identical paired rows enter each total, including reference fallbacks."""
    if frozen['version'] != 1 or frozen['upper_edges'] != EDGES:
        raise ValueError('unsupported z-level freeze')
    if amendment is not None and (amendment['version'] != 2 or amendment['upper_edges'] != EDGES):
        raise ValueError('unsupported z multiplier amendment')
    excluded = Counter()
    families = {}
    for digest, rows in frame.groupby('artifact_sha256', dropna=False):
        spec = artifacts.get(digest)
        fitted = frozen['artifacts'].get(digest)
        if spec is None or fitted is None:
            excluded['unknown_artifact'] += len(rows)
            continue
        kept, vectors = [], []
        for i, row in rows.iterrows():
            if row.family != fitted['family'] or spec['family'] != fitted['family']:
                excluded['family_mismatch'] += 1
                continue
            try:
                vector = json.loads(row.get('features'))
                if not isinstance(vector, dict) or set(vector) != set(spec['names']):
                    raise ValueError('input keys differ')
                if any(v is not None and (type(v) not in (float, int) or not np.isfinite(float(v)))
                       for v in vector.values()):
                    raise ValueError('invalid input value')
            except (ValueError, TypeError, OverflowError):
                excluded['invalid_vector'] += 1
                continue
            kept.append(i)
            vectors.append(vector)
        if not kept:
            continue
        rows = rows.loc[kept]
        z = live_z(spec, pd.DataFrame(vectors))
        valid = rows.gate_accepted.eq(z <= 3).fillna(False).to_numpy(dtype=bool)
        valid &= rows.multiplier.eq(spec['k']).fillna(False).to_numpy(dtype=bool)
        excluded['gate_or_k_mismatch'] += int((~valid).sum())
        rows, z = rows[valid], z[valid]
        pred = rows.prediction_seconds.to_numpy(float)
        ref = rows.comparison_reference.to_numpy(float)
        y = rows.cpu_time.to_numpy(float)
        add, mult = allowances(fitted, z, pred, ref)
        fixed = minute(np.minimum(ref, pred * spec['k']))
        arms = dict(reference=ref, fixed_candidate=fixed, fixed_gated=np.where(z <= 3, fixed, ref),
                    cumulative_buffer=add, band_multiplier=mult)
        if amendment is not None:
            entries = amendment['artifacts'][digest]['bands']
            arms['qualified_multiplier'] = z_qualification.apply_bands(z, pred, ref, EDGES, entries)
        durations = np.searchsorted(z_qualification.DURATION_EDGES, y)
        bands = np.searchsorted(EDGES, z)
        cells = {}
        for i, name in enumerate(('z_le_1', '1_lt_z_le_2', '2_lt_z_le_3', 'z_gt_3', 'all')):
            mask = np.ones(len(y), dtype=bool) if name == 'all' else bands == i
            cells[name] = summarize(mask, y, arms)
            cells[name]['by_actual_duration'] = {
                duration: summarize(mask & (durations == j), y, arms)
                for j, duration in enumerate(z_qualification.DURATIONS)}
        families[fitted['family']] = cells
    return dict(input_rows=len(frame), excluded=dict(excluded), families=families,
                band_multiplier_status='original diagnostic')


def summarize(mask, y, arms):
    return dict(jobs=int(mask.sum()), arms={
        arm: dict(shortfalls=int((y[mask] > a[mask]).sum()), allowance_seconds=float(a[mask].sum()))
        for arm, a in arms.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifacts', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--amendment', action='store_true', help='build the duration qualification freeze')
    args = parser.parse_args()
    result = build(args.artifacts, args.amendment)
    with args.out.open('x') as f:
        f.write(json.dumps(result, indent=2, allow_nan=False) + '\n')


if __name__ == '__main__':
    main()
