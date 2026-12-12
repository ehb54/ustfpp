"""The stage 1 freeze: load, hash-check, and per-family cohorts with reference limits (protocol §2-3)."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
FREEZE = ROOT / 'analysis/final_dataset_2026-10-02'
#: Outcome-blind smoke test (PEARC27_SMOKE=1): runtimes are shuffled across jobs after the hash check, so every
#: code path runs on real-shaped data without revealing any real result. Output goes to results_smoke/.
SMOKE = os.environ.get('PEARC27_SMOKE') == '1'
RESULTS = PAPER / ('results_smoke' if SMOKE else 'results')

END = 1790035200        # 2026-09-22 00:00 UTC: the freeze's cut
HOLDOUT = 1767225600    # 2026-01-01 00:00 UTC: development before, holdout from
EXPECTED = {            # content SHA-256 of the decompressed files (protocol §2)
    'jobs.tsv.gz': '9faa8cd1025dc7f3d153d2845c41e1a34d38e27fd626b68d8ebe7ef7db633cfd',
    'table.tsv.gz': '87ecbe2bae05ec49d9abf450d9f381d0dfdd4f596829fbbbabf310e923de512c',
}


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def content_sha(path):
    h = hashlib.sha256()
    with gzip.open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def check(name):
    p = FREEZE / name
    got = content_sha(p)
    if got != EXPECTED[name]:
        raise SystemExit(f'{p}: content hash {got} is not the stage 1 freeze ({EXPECTED[name]}); stopping.')
    return p


def table():
    """The analysis cohort (experiment 95's rules on the freeze), hash-checked."""
    d = pd.read_csv(check('table.tsv.gz'), sep='\t', low_memory=False)
    d['endTime'] = pd.to_numeric(d.endTime, errors='coerce')
    if SMOKE:
        d['cpu_time'] = np.random.default_rng(0).permutation(d.cpu_time.to_numpy())
    return d


def jobs(usecols=None):
    """Every job after cleaning, hash-checked. Strings are kept as read ('NA' for missing)."""
    j = pd.read_csv(check('jobs.tsv.gz'), sep='\t', dtype=str, keep_default_na=False, usecols=usecols)
    if SMOKE and 'CPUTime' in j:
        j['CPUTime'] = np.random.default_rng(0).permutation(j.CPUTime.to_numpy())
    return j


def family(t, fam):
    """One family's cohort rows in the order every source study used."""
    return t[t.family.eq(fam)].sort_values(['submit_time', 'qualified_id']).reset_index(drop=True)


def with_reference(d, fam):
    """Attach P1's formula_seconds (NaN where the harness gave none)."""
    f = pd.read_csv(RESULTS / 'reference' / f'formula_{fam}.tsv', sep='\t', dtype={'qualified_id': str})
    d = d.merge(f[['qualified_id', 'formula_seconds']], on='qualified_id', how='left', validate='one_to_one')
    return d.sort_values(['submit_time', 'qualified_id']).reset_index(drop=True)


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=1, default=_default, allow_nan=True) + '\n')


def _default(x):
    if isinstance(x, (np.integer,)): return int(x)
    if isinstance(x, (np.floating,)): return float(x)
    if isinstance(x, (np.bool_,)): return bool(x)
    return str(x)
