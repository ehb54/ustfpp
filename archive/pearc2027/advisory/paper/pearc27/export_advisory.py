"""Freeze one runtime-prediction artifact for the production advisory.

WHAT THIS IS. The advisory integration evaluates a frozen model in PHP at
submission time. This writes that frozen file: the inputs, the vocabulary, the
imputer and scaler statistics, the Ridge coefficients, the admission gate and
the policy multiplier. Nothing else produces it, and the PHP holds no copy of
any value in it.

WHAT IT REPLACES. analysis/79_prospective_shadow/refit/refit.py did this for
the rehearsal. That script loads its data and fit helpers from
analysis/maintenance_2026_holdout/run_2026.py, which is a maintenance study
rather than the paper's recipe, so a model exported from it is not the model the
paper evaluates. This reads the stage 1 freeze through pearc27.data, encodes
through pearc27.features and fits through pearc27.policy, so the exported model
and every offline comparison come from one recipe.

WHAT IS DELIBERATELY NOT HERE.

  - No cluster map. The advisory resolves a destination name to its code in
    runtime_cluster_map.php, from the same table the extraction assigns codes
    with. Shipping a second copy inside the artifact would be two sources for
    one fact.
  - No reimplementation of the collector's string coding. The table below is
    copied out of the collector's own format file, for the inputs this model
    uses, so the live adapter codes a label exactly as the training rows were.
  - No retraining, no online update, no adaptive guard. One artifact for the
    evaluation window.
  - No installation. This writes a file; putting it on a host is a deployment
    step, and the window must not open on an artifact nobody chose.

THE MULTIPLIER IS NEVER SILENTLY CHOSEN. --multiplier is required, and it is
either a number or the word 'rule'. A number is a judgement and is recorded as
one. 'rule' takes this family's own feasibility choice at the origin, which is a
derivation and is recorded as that instead. What the exporter will not do is
pick one without being asked, which would present a decision as a derivation.

Each family's rule chooses for that family: the smallest total allowance among
the multipliers whose allowance overran at most 1% of gate-accepted jobs in the
calibration window. Carrying one family's number over to another is a judgement
about both, so it has to be typed out as a number to happen at all.

USAGE

    python -m pearc27.export_advisory --out <dir> --multiplier rule \\
        [--origin <epoch>] [--family 2DSA]

The origin defaults to the freeze's cut. Everything fitted uses only outcomes
that completed before it.
"""
import argparse
import hashlib
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from . import data
from . import features as b
from .policy import KS, fit, minute

#: The artifact's own contract version. The PHP evaluator rebuilds the column
#: order from names and vocabulary and refuses a file whose recorded order
#: disagrees, so a change in shape here is caught there rather than mis-scored.
ARTIFACT_SCHEMA = 1

#: Parity between this fit and the serialised file, as a relative difference.
PARITY_TOLERANCE = 1e-9

#: An input must have been determined on at least this share of the cohort's
#: rows to be fitted on. Below it the coefficient comes from too few rows to be
#: worth anything, while standardisation by those rows' own narrow spread turns
#: any live occurrence into a departure of tens of standard deviations.
#:
#: The exact value does not matter here and should not be tuned: across the
#: three families the least-supported real input sits at 72.6% support and the
#: one thing this excludes sits at 0.31%, so anything in between gives the same
#: answer. Raising it towards 0.7 would start discarding real inputs.
MIN_SUPPORT = 0.05

#: The collector's format file. Some request parameters are labels in the XML
#: and numbers in the training table, and this is where that translation is
#: defined. The adapter sees the XML, so the model has to carry the same table.
FORMATTER = data.ROOT / 'dbutils/uslims_metadata_format.json'


def half_of(ts):
    """The calendar half-year a timestamp falls in, as 2026H1."""
    t = pd.to_datetime(ts, unit='s', utc=True)
    return t.year.astype(str) + 'H' + np.where(t.month <= 6, '1', '2')


def feasible_multiplier(y, pred, reference, accepted):
    """
    The smallest multiplier whose allowance overran at most 1% of accepted jobs.

    Returns None when the window is too small to say, which is not the same as
    "no multiplier works" and must not be read as one.
    """
    if accepted.sum() < 50:
        return None

    for k in KS:
        allowance = minute(np.minimum(k * pred[accepted], reference[accepted]))
        if np.mean(y[accepted] > allowance) <= 0.01:
            return k

    return None


def replay_by_half(d, origin, family):
    """
    What the multiplier rule would have chosen in each complete half-year
    before the origin, by a forward-only annual replay.

    Evidence for the chosen multiplier, not a choice. Reported so a reader can
    see whether the pilot's figure is conservative against history rather than
    taking that on assertion.
    """
    st = d.submit_time.to_numpy()
    en = d.endTime.to_numpy()
    y = d.cpu_time.to_numpy(float)
    reference = d.formula_seconds.to_numpy(float)
    usable = np.isfinite(reference) & (reference > 0)
    halves = half_of(st)
    per_half = {}

    names, cats = b.schema(family)[0]['repaired']
    origin_year = pd.Timestamp(origin, unit='s', tz='UTC').year

    for year in range(2020, origin_year + 1):
        year_start = b.timestamp(f'{year}-01-01')
        year_stop = min(b.timestamp(f'{year + 1}-01-01'), origin)
        gate = b.accepted_gate(d, b.split_masks(st, en, year)[0]['full'], family)
        fitted = fit(d, year_start, gate, names, cats)

        if fitted is None:
            continue

        pred = fitted[0]
        in_year = (st >= year_start) & (st < year_stop) & (en < origin) & usable

        for half in sorted(set(halves[in_year])):
            ends = (b.timestamp(f'{half[:4]}-07-01') if half.endswith('1')
                    else b.timestamp(f'{int(half[:4]) + 1}-01-01'))

            # Complete half-years only: a partial one understates the tail.
            if ends > origin:
                continue

            rows = in_year & (halves == half)
            per_half[half] = feasible_multiplier(y[rows], pred[rows], reference[rows], gate[rows])

    return per_half


def input_spec(d, names, cats, train):
    """
    What the adapter needs to know about each input, beyond its name.

    missing_in_training is how often the extraction could not determine the
    value. An input that was never missing is one a live request must carry: if
    it is absent at submission time the adapter read the wrong place, and
    imputing it would turn a populated operand into a missing one. Anything that
    was sometimes missing is legitimately optional and the fitted imputer
    handles it exactly as it did here.

    Publishing the rate rather than a required flag keeps the judgement with the
    reader: a threshold in this file would be a policy hidden in a serialiser.
    """
    spec = {}

    for name in names:
        values = pd.to_numeric(d[name], errors='coerce')
        spec[name] = dict(
            categorical=name in cats,
            # From the dataset rather than the job's own parameters.
            dataset_scoped=name.startswith('ds0.'),
            missing_in_training=float(values.isna().mean()),
            missing_in_training_rows=int(values.isna().sum()),
            missing_in_fit=float(values[train].isna().mean()),
        )

    return spec


def string_codes(names):
    """
    The label-to-number table for every input that has one, from the collector.

    WHY THIS HAS TO BE IN THE ARTIFACT. A few request parameters are words in
    the XML and numbers in the training data: PCSA's curve_type is SL or IS or
    All in a request and 4 or 2 or 6 in the table, and GA's bucket axis types
    are the same. The collector translates them through its format file. The
    adapter reads the request directly, so without this table it sees a word
    where the model expects a number. For curve_type, which every PCSA job
    carries, that is the difference between a served family and one that records
    nothing but input errors.

    Copied rather than reimplemented, and only for the names this model uses, so
    the published table cannot drift from the collector's and cannot grow into a
    second definition of the collector's whole schema.
    """
    text = chr(10).join(line for line in FORMATTER.read_text().splitlines()
                        if not line.lstrip().startswith('#'))
    mapping = json.loads(text)['string_mapping']
    codes = {}

    for key, table in mapping.items():
        if not key.startswith('job.jobParameters.'):
            continue

        # job.jobParameters.<parameter>.@attributes.<field>, where a field other
        # than value is an attribute the adapter names <parameter>_<field>.
        parts = key.split('.')
        parameter, field = parts[2], parts[-1]
        name = parameter if field == 'value' else parameter + '_' + field

        if name in names:
            codes[name] = {str(label): float(code) for label, code in table.items()}

    return codes


def drop_unsupported(d, names, cats, min_support):
    """
    Remove inputs the extraction almost never determined.

    WHY THE EXPORTER AND NOT THE SCHEMA. features.schema() reproduces a prior
    study's feature set exactly, and gates R6 and R7 require that it keep doing
    so, so the rule cannot live there. The artifact this writes is a deployment
    decision rather than a paper arm, and it records which inputs it dropped and
    why, so the difference from the paper's arm is stated in the file itself.

    WHY THESE INPUTS EXIST AT ALL. The prior set was enumerated from the
    archive's request fields and reconstructed faithfully by design: a baseline
    that silently lost inputs would not be the prior baseline. The selection
    that followed dropped a column with a single distinct value and asked
    nothing about how many rows had one, so a parameter from a submission format
    retired years ago survives if it merely varied while it was in use.

    @return the kept names, the kept categoricals, and a record of each drop
    """
    kept, dropped = [], {}

    for name in names:
        values = pd.to_numeric(d[name], errors='coerce')
        support = float(values.notna().mean())

        if support < min_support:
            dropped[name] = dict(
                support=support,
                rows_with_a_value=int(values.notna().sum()),
                rows=int(len(values)),
                reason=f'determined on {support:.4%} of rows, below the {min_support:.0%}'
                       ' an input must have to be fitted on')
        else:
            kept.append(name)

    return kept, {c for c in cats if c in kept}, dropped


def sparse_inputs(spec, threshold=0.95):
    """
    Inputs the extraction almost never determined, with what they can still do.

    WHY THIS IS DISCLOSED RATHER THAN DROPPED. An input present on a handful of
    training rows is standardised by the spread of those rows, which is small,
    so a live request that carries one produces a z-score of tens of standard
    deviations. The ridge penalty shrinks the coefficient to near nothing, but
    a tiny coefficient times a very large z is still a shift in the answer, and
    it is an extrapolation the fit never saw.

    The admission gate catches most of it, because the same departure is large
    there too, but not a value near the mean of the few rows that had one.

    Dropping the input is a change to the frozen feature list and so a decision
    about the model, not something a serialiser should take. What this does is
    make it impossible to export one without the report saying so.
    """
    order = spec['encoding']['column_order']
    scale = spec['scaler_scale']
    coef = spec['coef']
    found = {}

    for name, about in spec['inputs'].items():
        if about['missing_in_training'] <= threshold:
            continue

        columns = {}

        for i, label in enumerate(order):
            if label in (f'log1p({name})', f'isnan({name})') or label.startswith(f'{name}=='):
                # Per-unit sensitivity: the coefficient divided by the spread it
                # was standardised by, which is what makes a near-constant
                # column able to move an answer at all.
                columns[label] = dict(scaler_scale=scale[i], coef=coef[i],
                                      log10_per_unit=(coef[i] / scale[i]) if scale[i] else None)

        found[name] = dict(missing_in_training=about['missing_in_training'],
                           missing_in_training_rows=about['missing_in_training_rows'],
                           columns=columns)

    return found


def design_order(d, names, cats, train):
    """
    The design columns, labelled as the evaluator labels them.

    One indicator per training-unique level for a categorical input, otherwise
    one transformed numeric, then a missing-value flag for every input. The
    evaluator rebuilds this from names and vocabulary and compares, so the two
    cannot drift apart silently.
    """
    vocabulary, order = {}, []

    for name in names:
        values = pd.to_numeric(d[name], errors='coerce').to_numpy(float)

        if name in cats:
            levels = [float(v) for v in np.unique(values[train][np.isfinite(values[train])])]
            vocabulary[name] = levels
            order += [f'{name}=={v}' for v in levels]
        else:
            order.append(f'log1p({name})')

        order.append(f'isnan({name})')

    return vocabulary, order


def gate_statistics(d, train, family):
    """
    The admission gate's population statistics.

    CPUCount is excluded: it is only known once a job has run, so a model
    fitted with it cannot be evaluated at submission time. The gate describes
    the population rather than the design matrix, so it may name a column that
    is not a model input.
    """
    columns = [b.to_table_name(c) for c in b.prior_columns(family) if c != 'CPUCount']
    values = d[columns].apply(pd.to_numeric, errors='coerce').to_numpy(float)

    median = np.array([np.nanmedian(values[train, j]) if np.isfinite(values[train, j]).any() else 0.0
                       for j in range(values.shape[1])])
    filled = np.where(np.isnan(values), median, values)

    return dict(
        rule='abs z <= 3 on every varying prior column (features.accepted_gate)',
        columns=columns,
        median=[float(v) for v in median],
        mean=[float(v) for v in filled[train].mean(0)],
        sd=[float(v) for v in filled[train].std(0, ddof=1)],
    ), filled, median


def score_serialised(spec, d):
    """
    Score rows straight from the written artifact.

    Independent of the fitted objects on purpose: this is what proves the file
    reproduces the fit, and it is the same arithmetic the PHP evaluator does.
    """
    names, cats = spec['names'], set(spec['cats'])
    vocabulary = spec['encoding']['vocabulary']
    columns = []

    for name in names:
        values = pd.to_numeric(d[name], errors='coerce').to_numpy(float)
        missing = ~np.isfinite(values)

        if name in cats:
            for level in vocabulary[name]:
                columns.append(np.where(missing, 0.0, (values == level).astype(float)))
        else:
            columns.append(np.where(missing, np.nan, np.log1p(np.maximum(values, 0.0))))

        columns.append(missing.astype(float))

    x = np.column_stack(columns)
    imputed = np.array([np.nan if v is None else v for v in spec['imputer_statistics']], dtype=float)
    x = np.where(np.isnan(x), imputed, x)
    z = (x - np.array(spec['scaler_mean'])) / np.array(spec['scaler_scale'])

    return 10 ** np.clip(z @ np.array(spec['coef']) + spec['intercept'], -6, 12)


def export(origin, multiplier, family, out, cohort=None, min_support=MIN_SUPPORT):
    """Fit at the origin and write the artifact plus its summary."""
    out.mkdir(parents=True, exist_ok=True)

    d = cohort if cohort is not None else data.with_reference(
        data.family(data.table(), family), family)

    # The origin, not the freeze's cut. split_masks() bounds its test window by
    # this, so setting it here means no mask built during the export can reach
    # an outcome at or after the moment the model is fitted at, whatever the
    # origin is. The replay below only uses the training mask, which does not
    # depend on it, but a later change that used a test mask would otherwise
    # silently look into the future.
    b.set_cutoff(int(origin))

    names, cats = b.schema(family)[0]['repaired']
    names, cats, dropped = drop_unsupported(d, names, cats, min_support)
    st = d.submit_time.to_numpy()
    en = d.endTime.to_numpy()
    y = d.cpu_time.to_numpy(float)

    # Six months of calibration separates fitting from the multiplier's
    # evidence, which is the paper's recipe and not something to shorten here.
    calibration_start = (pd.Timestamp(origin, unit='s', tz='UTC')
                         - pd.DateOffset(months=6)).timestamp()
    train = (st < calibration_start) & (en < calibration_start)

    if train.sum() < 200:
        raise SystemExit(f'only {int(train.sum())} rows complete before the calibration start; refusing to fit')

    gate = b.accepted_gate(d, train, family)
    fitted = fit(d, origin, gate, names, cats)

    if fitted is None:
        raise SystemExit('the window model could not be fitted at this origin')

    pred_fitted, rule_multiplier = fitted[0], fitted[1]

    # The rule, when asked for. Its value comes from policy.fit at this origin,
    # which asserts that nothing it saw ended at or after the calibration start
    # for training or at or after the origin for the window, so taking it here
    # is a derivation rather than a judgement carried in from elsewhere.
    if multiplier is None:
        if rule_multiplier is None:
            raise SystemExit('the rule could not choose a multiplier at this origin;'
                             ' pass one explicitly or widen the window')

        multiplier = float(rule_multiplier)
        provenance = ("this family's own feasibility rule at the origin"
                      ' (pearc27.policy.fit): the smallest total allowance among the'
                      ' multipliers whose allowance overran at most 1% of gate-accepted'
                      ' jobs in the calibration window')
    else:
        provenance = ('chosen for the advisory window and frozen before it opened;'
                      ' informed by results already seen, so not an independent derivation.'
                      " This family's own rule would have chosen k_rule_at_origin.")

    # Refit here to read the coefficients out. fit() returns predictions only,
    # and the artifact needs the fitted objects themselves.
    x = b.encode(d, train, names, cats)
    imputer = SimpleImputer(keep_empty_features=True)
    scaler = StandardScaler()
    z = scaler.fit_transform(imputer.fit_transform(x[train]))

    with threadpool_limits(limits=2):
        model = Ridge(alpha=1.0).fit(z, np.log10(y[train]))

    vocabulary, order = design_order(d, names, cats, train)
    gate_spec, gate_filled, gate_median = gate_statistics(d, train, family)
    per_half = replay_by_half(d, origin, family)

    spec = dict(
        artifact_schema=ARTIFACT_SCHEMA,
        family=family,
        target='log10_cpu_time_seconds',
        arm='runtime_ridge_repaired',
        learner='ridge',
        alpha=1.0,
        origin=float(origin),
        train_end=float(calibration_start),
        # The decision, and what the rule would have said. Separate keys so the
        # two can never be read as the same thing.
        k=float(multiplier),
        k_provenance=provenance,
        k_rule_at_origin=rule_multiplier,
        k_rule_by_half=per_half,
        cap='min(k x prediction, formula reference), rounded up to whole minutes, floor 60s',
        names=list(names),
        cats=sorted(cats),
        inputs=input_spec(d, names, cats, train),
        # What the paper's arm has and this model does not, with the reason.
        # Recorded in the artifact because the deployed model's input set is
        # then self-describing rather than needing this script to explain it.
        inputs_dropped_for_support=dropped,
        min_support=min_support,
        string_codes=string_codes(names),
        n_train=int(train.sum()),
        encoding=dict(
            rule='pearc27.features.encode',
            numeric_transform='log1p(max(value,0))',
            categorical='one indicator per training-unique value, np.unique order',
            nan_flag='one per input name, appended after its column(s)',
            vocabulary=vocabulary,
            column_order=order,
            n_columns=len(order),
        ),
        gate=gate_spec,
        imputer_statistics=[None if not np.isfinite(v) else float(v) for v in imputer.statistics_],
        scaler_mean=[float(v) for v in scaler.mean_],
        scaler_scale=[float(v) for v in scaler.scale_],
        coef=[float(v) for v in model.coef_],
        intercept=float(model.intercept_),
        provenance=dict(
            freeze_table_sha256=data.EXPECTED['table.tsv.gz'],
            freeze_jobs_sha256=data.EXPECTED['jobs.tsv.gz'],
            exporter='pearc27.export_advisory',
            python=platform.python_version(),
            numpy=np.__version__,
            sklearn=sklearn.__version__,
        ),
    )

    artifact = out / f'runtime_{family}_ridge.json'
    # allow_nan=False: a NaN is not JSON and the PHP evaluator would refuse the
    # file, so it has to fail here rather than on the host.
    artifact.write_text(json.dumps(spec, indent=1, allow_nan=False) + '\n')

    summary = verify(spec, artifact, d, pred_fitted, gate, gate_filled, gate_median,
                     origin, calibration_start, train, multiplier, per_half, rule_multiplier,
                     min_support)
    data.write_json(out / 'summary.json', summary)

    return summary


def verify(spec, artifact, d, pred_fitted, gate, gate_filled, gate_median,
           origin, calibration_start, train, multiplier, per_half, rule_multiplier,
           min_support):
    """
    Check the written file against the fit, and that nothing leaked.

    Every one of these has failed at least once in a rehearsal, which is why
    they are checks and not comments.
    """
    checks = {}

    # The file reproduces the fit it came from.
    serialised = score_serialised(spec, d)
    worst = float(np.max(np.abs(serialised / pred_fitted - 1)))
    checks['parity_max_relative'] = worst
    checks['parity'] = worst <= PARITY_TOLERANCE

    # The gate recomputed from the written statistics agrees with the fitted one.
    sd = np.array(spec['gate']['sd'])
    mean = np.array(spec['gate']['mean'])
    z = np.abs((gate_filled - mean) / np.where(sd > 0, sd, 1))
    checks['gate'] = bool(np.array_equal(np.where(sd > 0, z, 0).max(1) <= 3, gate))

    # Nothing fitted may know about an outcome at or after the origin.
    en = d.endTime.to_numpy()
    checks['no_future_outcome'] = bool(en[train].max() < calibration_start)

    # CPUCount is known only after a job runs: in the inputs it would make the
    # model unusable at submission time.
    checks['no_post_hoc_inputs'] = 'CPUCount' not in spec['names']

    # The evaluator rebuilds the column order and refuses a file that disagrees.
    checks['column_count'] = (len(spec['encoding']['column_order'])
                              == len(spec['coef']) == len(spec['scaler_mean'])
                              == len(spec['scaler_scale']) == len(spec['imputer_statistics']))

    # The multiplier is the one asked for. In rule mode that is the rule's own
    # value at this origin, so the two must be the same number and the artifact
    # must say which of the two it was.
    checks['multiplier_is_the_decision'] = (
        spec['k'] == float(multiplier)
        and (spec['k'] == float(rule_multiplier) if 'feasibility rule' in spec['k_provenance'] else True))

    # Every label the published table codes to must be a value this input
    # actually took in training, and every training value must be reachable
    # through the table. A formatter edited after the data was collected would
    # otherwise hand the adapter a code the model has no indicator for.
    covered = True

    for name, table in spec['string_codes'].items():
        values = pd.to_numeric(d[name], errors='coerce').to_numpy(float)
        seen = set(np.unique(values[train][np.isfinite(values[train])]).tolist())
        covered = covered and seen <= set(table.values())

    checks['string_codes_cover_training'] = bool(covered)

    # Nothing fitted may be below the support floor, and nothing dropped may
    # still be in the design. The second half is what catches a filter applied
    # to the names and not to the columns built from them.
    supported = all(spec['inputs'][n]['missing_in_training'] <= 1.0 - min_support
                    for n in spec['names'])
    absent = all(not any(label == f'log1p({n})' or label == f'isnan({n})'
                         or label.startswith(f'{n}==')
                         for label in spec['encoding']['column_order'])
                 for n in spec['inputs_dropped_for_support'])
    checks['every_input_meets_the_support_floor'] = bool(supported and absent)

    checks['sha256'] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    checks['all_passed'] = all(v for k, v in checks.items()
                               if isinstance(v, bool))

    st = d.submit_time.to_numpy()
    calibration = (st >= calibration_start) & (st < origin) & (en < origin)

    return dict(
        artifact=artifact.name,
        origin=pd.Timestamp(origin, unit='s', tz='UTC').isoformat(),
        calibration_start=pd.Timestamp(calibration_start, unit='s', tz='UTC').isoformat(),
        rows=len(d),
        n_train=int(train.sum()),
        accepted_share_in_calibration=float(gate[calibration].mean()) if calibration.any() else None,
        multiplier=float(multiplier),
        multiplier_the_rule_would_have_chosen=rule_multiplier,
        multiplier_by_half_year=per_half,
        # Inputs the extraction almost never had. Not a failure: a disclosure,
        # because a live request that carries one is extrapolating far outside
        # the rows the coefficient came from.
        sparse_inputs=sparse_inputs(spec),
        inputs_dropped_for_support=spec['inputs_dropped_for_support'],
        verification=checks,
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description='Freeze a runtime-prediction artifact.')
    parser.add_argument('--out', required=True, type=Path, help='directory for the artifact and its summary')
    parser.add_argument('--multiplier', required=True,
                        help="the frozen policy multiplier: a number, or 'rule' to take this family's"
                             " own feasibility choice at the origin. Either way it is recorded with"
                             ' its provenance.')
    parser.add_argument('--origin', type=int, default=data.END,
                        help=f'epoch seconds; only outcomes before it are used (default {data.END})')
    parser.add_argument('--family', default='2DSA', help='analysis family (default 2DSA)')
    parser.add_argument('--min-support', type=float, default=MIN_SUPPORT,
                        help='drop an input determined on less than this share of rows'
                             f' (default {MIN_SUPPORT})')
    args = parser.parse_args(argv)

    chosen = None if str(args.multiplier).strip().lower() == 'rule' else float(args.multiplier)
    summary = export(args.origin, chosen, args.family, args.out, min_support=args.min_support)
    print(json.dumps(summary, indent=1, default=str))

    return 0 if summary['verification']['all_passed'] else 1


if __name__ == '__main__':
    sys.exit(main())
