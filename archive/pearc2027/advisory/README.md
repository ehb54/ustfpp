# PEARC’27 runtime advisory

This source snapshot includes the Ridge exporter, multiplier selection, pilot reader, synthetic tests, feature definitions and frozen z-level policies. The exporter reads the collector’s job-parameter label mappings. The copy here contains that portion of format 3.2.

## Run the pilot reader

Use Python 3.9 and the pinned requirements. Run these commands from this directory. Supply your local paths to the two TSVs and the directory of archived model JSON files.

```sh
cd paper
python -m pip install -r requirements.txt
python -m unittest pearc27.test_readout_advisory pearc27.test_z_levels
python -m pearc27.readout_advisory --records records.tsv --outcomes outcomes.tsv \
    --artifacts models --z-levels --out report
```

The report is `report/readout.json`. Records come from `gfac.runtime_prediction`. Outcomes need `us3_db`, `request_id`, elapsed program runtime in seconds (`cpu_time`) and `CPUCount`. Pass the optional request-history and window files to apply standard-job, host and date restrictions. Without request history, the reader reports a broader population. The reader’s module docstring describes the other inputs.

## Frozen z-level comparisons, 12 December 2026

**Amended later on 12 December.** The original band multipliers below are a historical diagnostic. No family qualified for a multiplier under the monotonicity, duration-support and single-job stability rules. The reader reports the resulting incumbent fallback and shortfalls by actual duration within each z band. [Amendment, counts and reproduction command](paper/Z_MULTIPLIER_AMENDMENT_2026-12-12.md)

The fit uses historical submissions from 22 March up to 22 September 2026 UTC, completed before the latter cutoff, with a positive formula reference. Each frozen table is keyed by the SHA-256 of the family’s runtime artifact. Each new comparison uses the same prediction, comparison reference and completed jobs as its paired fixed-k comparators. The archive and the stored vector both go through the adapter’s feature-name projection, then the gate’s median imputation and maximum absolute z. Gate-only operands take the stored median in both settings.

* **Cumulative additive buffer.** For z ≤ 3, add the largest absolute runtime error among calibration jobs with distance ≤ this job’s exact z. Ties enter together. The table stores only increases in the running maximum. Fall back to the reference below the first observation and above z = 3.
* **Z-band multiplier.** In each band (z ≤ 1, 1 < z ≤ 2, 2 < z ≤ 3), take the smallest k in 1, 2, 5, 8, 12, 20, 35, 60 giving at most 1% calibration shortfalls under the reference cap and minute rounding. Require 50 calibration jobs per band. Use the reference for an unsupported or infeasible band and for z > 3.
* For both arms, cap a learned allowance at the reference, round up to a whole minute, and apply the 60-second minimum. A fallback returns the comparison reference directly. The JSON reports job counts, total allowance seconds and shortfall counts by family and band, with paired gated and ungated fixed-k controls and the incumbent. Hash, feature-vector, and gate/multiplier exclusions are counted.

| Family | Calibration counts by band (≤1 / 1–2 / 2–3) | Frozen k by band |
|---|---|---|
| Standard 2DSA | 3,254 / 6,878 / 3,216 | 20 / 12 / 12 |
| GA | 216 / 321 / 253 | 5 / 5 / 2 |
| PCSA | 0 / 52 / 115 | fallback / 20 / 5 |

The freeze SHA-256 is `fd022d95c603e1aa536b60de5057a9b463f1ce431387c1ee1a2efea90f630efc`. No pilot records or outcomes were used in this fit. This date documents the December addition. It does not establish that all observers were blind before the freeze.

## Rebuild with authorized historical inputs

The fit requires the internal stage-1 `analysis/final_dataset_2026-10-02/table.tsv.gz` under this directory and the three `paper/results/reference/formula_<family>.tsv` files. The table's decompressed content hash is checked by the loader. The reference hashes are in the z-level freeze. These row-level files are held separately. Reading pilot records with existing artifacts does not require the historical files.

From `paper/`, write each artifact into its own directory to preserve its summary, then gather the three model JSONs to rebuild the z freeze.

```sh
mkdir -p models
for family in 2DSA GA PCSA; do
    python -m pearc27.export_advisory --family "$family" --multiplier rule --out "build/$family" || exit 1
    cp "build/$family/runtime_${family}_ridge.json" models/
done
python -m pearc27.z_levels --artifacts models --out rebuilt_z_levels.json
cmp rebuilt_z_levels.json data/z_levels_2026-12-12.json
```
