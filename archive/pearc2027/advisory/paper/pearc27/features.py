"""Feature lists, encoding, the accepted gate and the chronological split.

Copied unchanged from (sha256 prefixes):
  analysis/32_history_information_repair/run.py           ccd20ad8483e1caa  timestamp, schema, encode,
                                                                            accepted_gate, split_masks
  analysis/30_development_evaluation/run_feature_generations.py
                                                          31095557aa0e3cf2  prior_columns, to_table_name
Changes, and only these:
  * data files are read from paper/data/ (copies; hashes in paper/data/PROVENANCE.json);
  * experiment 32's module constant CUTOFF is a setting, `set_cutoff()`, which must be called before
    `split_masks`: the old value (1761056000) reproduces the source studies, `data.END` is the final run.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

DATA = Path(__file__).resolve().parents[1] / 'data'
COLDIR = DATA / 'columns'
LISTS = DATA / 'feature_lists'

SEED = 20260917            # experiment 32; used by split_masks' 'sampled' policy
CUTOFF = None              # set_cutoff() before split_masks
OLD_CUTOFF = 1761056000    # 2025-10-21, the source studies' development cutoff


def set_cutoff(value: int) -> None:
    global CUTOFF
    CUTOFF = int(value)


# --- experiment 30: run_feature_generations.py ---------------------------------------------------

def prior_columns(family: str) -> list[str]:
    f = COLDIR / f"raw_config_columns_{family.lower().replace('-','')}.txt"
    return [c.strip() for c in f.read_text().splitlines() if c.strip()]


#: GA's `bucket_fixed` contributes FOUR distinct prior columns -- a value plus
#: three type codes -- which the generic `.@attributes.value` rule cannot map.
_ATTR_SUFFIXES = ("fixedtype", "xtype", "ytype")


def to_table_name(col: str) -> str | None:
    """Map a prior column name onto this cache's column names."""
    if col == "CPUCount":
        return "CPUCount"
    if col == "job.cluster.@attributes.name":
        return "cluster"
    if col.endswith(".0"):
        return "ds0." + col[:-2]
    if col.startswith("job.jobParameters."):
        body = col[len("job.jobParameters."):]
        for suf in _ATTR_SUFFIXES:
            if body.endswith(f".@attributes.{suf}"):
                return f"{body[:-len(f'.@attributes.{suf}')]}_{suf}"
        if body.endswith(".@attributes.value"):
            return body[:-len(".@attributes.value")]
    return None


# --- experiment 32: run.py -----------------------------------------------------------------------

def timestamp(s):
    return pd.Timestamp(s, tz='UTC').timestamp()


def schema(family):
    p = LISTS / ('frozen_feature_lists_GA.json' if family == 'GA' else 'frozen_feature_lists.json')
    spec = json.loads(p.read_text())[family]
    out = {}
    for arm, columns in [('previous', spec['previous_inputs']),
                         ('repaired', spec['previous_inputs'] + spec['operand_columns_added'])]:
        names = sorted({c.split('==')[0].removesuffix('__isna') for c in columns}
                       - {'CPUCount'})
        cats = {c.split('==')[0] for c in columns if '==' in c}
        out[arm] = (names, cats)
    assert set(out['previous'][0]) < set(out['repaired'][0])
    return out, p


def encode(df, train, names, cats):
    """Learn categorical vocabulary only from training; preserve numeric NaN."""
    parts = []
    for name in names:
        s = pd.to_numeric(df[name], errors='coerce').to_numpy(float)
        if name in cats:
            for value in np.unique(s[train][np.isfinite(s[train])]):
                parts.append((s == value).astype(float))
        else:
            parts.append(np.log1p(np.maximum(s, 0)))
        parts.append(np.isnan(s).astype(float))
    return np.column_stack(parts)


def accepted_gate(df, train, family):
    names = [to_table_name(c) for c in prior_columns(family) if c != 'CPUCount']
    assert all(n in df for n in names), names
    x = df[names].apply(pd.to_numeric, errors='coerce').to_numpy(float)
    med = np.array([np.nanmedian(x[train, j]) if np.isfinite(x[train, j]).any()
                    else 0 for j in range(x.shape[1])])
    x = np.where(np.isnan(x), med, x)
    mu, sd = x[train].mean(0), x[train].std(0, ddof=1)
    varying = sd > 0
    return (np.abs((x[:, varying] - mu[varying]) / sd[varying]).max(1) <= 3)


def split_masks(st, end, year):
    assert CUTOFF is not None, 'call features.set_cutoff() first'
    origin = timestamp(f'{year}-01-01')
    cal_start = timestamp(f'{year-1}-07-01')
    recent_start = timestamp(f'{year-3}-07-01')
    test_end = min(timestamp(f'{year+1}-01-01'), CUTOFF + 1)
    full = (st < cal_start) & (end < cal_start)
    recent = full & (st >= recent_start)
    cal = (st >= cal_start) & (st < origin) & (end < origin)
    test = (st >= origin) & (st < test_end) & (end <= CUTOFF)
    sampled = np.zeros(len(st), bool)
    rng = np.random.default_rng(SEED + year)
    sampled[rng.choice(np.flatnonzero(full), int(recent.sum()), replace=False)] = True
    assert not np.any(full & cal) and not np.any(cal & test)
    return {'full': full, 'recent': recent, 'sampled': sampled}, cal, test
