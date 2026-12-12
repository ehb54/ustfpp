"""Fix what the readout needs from before the window: drift thresholds, Last-2 multipliers, historical inputs.

    python -m pearc27.readout_calibration --artifacts <dir> --fixed-at <UTC time> \
        --thresholds-out thresholds.json --inputs-out inputs.json
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import data
from . import readout_pilot as pilot
from .export_advisory import score_serialised

FAMILIES = ('2DSA', 'GA', 'PCSA')


def gate_of(spec, frame):
    """The admission gate from the artifact's published statistics."""
    gate = spec['gate']
    x = np.column_stack([pd.to_numeric(frame[n], errors='coerce').to_numpy(float) for n in gate['columns']])
    x = np.where(np.isnan(x), np.array(gate['median'], dtype=float), x)
    sd, mean = np.array(gate['sd'], dtype=float), np.array(gate['mean'], dtype=float)

    return np.where(sd > 0, np.abs((x - mean) / np.where(sd > 0, sd, 1)), 0).max(1) <= 3


def history_of(table):
    """Every cohort job as Last-2 history; custom-grid runs belong to the 2DSA family."""
    return pd.DataFrame(dict(
        us3_db=table.dbname.to_numpy(),
        request_id=pd.to_numeric(table.request_id, errors='coerce').to_numpy(float),
        submitter=table.submitter_hash.to_numpy(),
        family=table.family.replace({'2DSA-CG': '2DSA'}).to_numpy(),
        submit_epoch=table.submit_time.to_numpy(float),
        end_epoch=table.endTime.to_numpy(float),
        cpu_time=table.cpu_time.to_numpy(float),
        completed=np.ones(len(table), bool),
    ))


def family_thresholds(spec, rows, history, digest):
    """One family's thresholds and Last-2 multiplier, over its calibration rows."""
    origin, cal_start = spec['origin'], spec['train_end']
    st, en = rows.submit_time.to_numpy(float), rows.endTime.to_numpy(float)
    mask = (st >= cal_start) & (st < origin) & (en < origin) & rows.formula_seconds.gt(0).to_numpy()
    cal = rows[mask].reset_index(drop=True)
    y = cal.cpu_time.to_numpy(float)
    reference = cal.formula_seconds.to_numpy(float)
    prediction = score_serialised(spec, cal)
    first, last = np.floor(cal_start / pilot.DAY), np.floor((origin - 1) / pilot.DAY)

    out = pilot.drift_thresholds(st[mask], y, prediction, float(spec['k']), reference, first, last)
    out['artifact_sha256'] = digest
    out['learned_k'] = float(spec['k'])

    targets = pd.DataFrame(dict(
        us3_db=cal.dbname, submitter=cal.submitter_hash, family=spec['family'],
        submit_epoch=cal.submit_time.astype(float),
        request_id=pd.to_numeric(cal.request_id, errors='coerce').astype(float)))
    last2 = pilot.last2_predictions(targets, history)
    covered = np.isfinite(last2)
    accepted = gate_of(spec, cal)

    # Rule C (PROTOCOL.md) counts accepted jobs; the all-jobs choice is kept for transparency.
    out['last2'] = dict(
        k=pilot.calibrate_last2(y, last2, reference, accepted),
        k_all_jobs=pilot.calibrate_last2(y, last2, reference),
        calibration_jobs=int(len(y)),
        jobs_with_two_earlier_jobs=int(covered.sum()),
        gate_accepted_jobs=int((covered & accepted).sum()),
    )

    # Secondary: Last-2 at the learned model's own multiplier, fixed here, not chosen by the rule.
    fixed = pilot.last2_allowances(last2[covered], np.full(int(covered.sum()), out['learned_k']), reference[covered])
    out['last2_fixed'] = dict(
        k=out['learned_k'],
        source="the family's learned multiplier",
        calibration_exceedance_rate=float((y[covered] > fixed).mean()) if covered.any() else None,
    )

    return out


def build(artifacts, fixed_at):
    """Thresholds and historical inputs for every family with an artifact."""
    table = data.table()
    history = history_of(table)
    thresholds = dict(fixed_at=fixed_at, families={})
    inputs = {}

    for family in FAMILIES:
        path = sorted(Path(artifacts).glob(f'runtime_{family}_ridge*.json'))[0]
        spec = json.loads(path.read_text())
        rows = data.with_reference(data.family(table, family), family)
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        thresholds['families'][family] = family_thresholds(spec, rows, history, digest)

        train = (rows.submit_time.to_numpy(float) < spec['train_end']) & (rows.endTime.to_numpy(float) < spec['train_end'])
        inputs[family] = pilot.summarize_inputs(rows.loc[train, spec['names']], spec['cats'])

    return thresholds, inputs


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument('--artifacts', required=True, type=Path)
    parser.add_argument('--fixed-at', required=True, help='UTC time these values are fixed')
    parser.add_argument('--thresholds-out', required=True, type=Path)
    parser.add_argument('--inputs-out', required=True, type=Path)
    args = parser.parse_args(argv)

    thresholds, inputs = build(args.artifacts, args.fixed_at)
    data.write_json(args.thresholds_out, thresholds)
    data.write_json(args.inputs_out, inputs)

    return 0


if __name__ == '__main__':
    raise SystemExit(main())
