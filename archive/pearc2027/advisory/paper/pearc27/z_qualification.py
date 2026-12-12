"""Qualification of the amended z multiplier using historical calibration only."""
import numpy as np

from .policy import KS, minute

DURATION_EDGES = [60, 600, 3600, 18000]
DURATIONS = ['le_60s', '1_to_10_min', '10_to_60_min', '1_to_5_h', 'over_5_h']


def allowance(k, pred, ref):
    return np.minimum(ref, minute(k * pred))


def select_k(counts, misses):
    feasible = (100 * misses <= counts[:, None]).all(axis=0)
    return next((k for k, valid in zip(KS, feasible) if valid), None)


def qualify_band(pred, y, ref, original_k):
    limits = np.column_stack([allowance(k, pred, ref) for k in KS])
    missed = y[:, None] > limits
    informative = missed[:, 0] & (limits[:, -1] > limits[:, 0])
    durations = np.searchsorted(DURATION_EDGES, y)
    counts, misses, patterns = [], [], []
    cells = {}
    original = ref if original_k is None else minute(np.minimum(original_k * pred, ref))
    for i, name in enumerate(DURATIONS):
        mask = durations == i
        active = mask & informative
        cells[name] = dict(jobs=int(mask.sum()), informative=int(active.sum()),
                           original_shortfalls=int((y[mask] > original[mask]).sum()),
                           incumbent_shortfalls=int((y[mask] > ref[mask]).sum()))
        if i == 0:
            continue
        counts.extend([mask.sum(), active.sum()])
        misses.extend([missed[mask].sum(axis=0), missed[active].sum(axis=0)])
        # Deleting equal membership and miss indicators has the same effect on every k.
        patterns.append(np.unique(np.column_stack((informative[mask], missed[mask])), axis=0))

    counts, misses = np.array(counts), np.array(misses)
    result = dict(duration_cells=cells, local_k=None)
    if min(counts[1::2]) < 101:
        return dict(result, reason='insufficient_duration_support')
    chosen = select_k(counts, misses)
    if chosen is None:
        return dict(result, reason='no_feasible_k')
    for i, rows in enumerate(patterns):
        for pattern in rows:
            groups = [2*i, 2*i+1] if pattern[0] else [2*i]
            reduced_counts, reduced_misses = counts.copy(), misses.copy()
            reduced_counts[groups] -= 1
            reduced_misses[groups] -= pattern[1:].astype(int)
            if select_k(reduced_counts, reduced_misses) != chosen:
                return dict(result, reason='single_job_changes_k')
    return dict(result, local_k=chosen, reason='qualified')


def fit_bands(z, pred, y, ref, edges, original):
    bands = np.searchsorted(edges, z)
    results = []
    previous = 1
    for i, old_k in enumerate(original):
        mask = bands == i
        entry = qualify_band(pred[mask], y[mask], ref[mask], old_k)
        k = entry['local_k']
        previous = max(previous, k) if previous is not None and k is not None else None
        entry['effective_k'] = previous
        results.append(entry)
    return results


def apply_bands(z, pred, ref, edges, entries):
    result = ref.copy()
    bands = np.searchsorted(edges, z)
    for i, entry in enumerate(entries):
        k = entry['effective_k']
        if k is not None:
            mask = bands == i
            result[mask] = allowance(k, pred[mask], ref[mask])
    return result
