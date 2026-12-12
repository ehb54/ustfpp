# Z-band multiplier amendment, 12 December 2026

The first freeze and its calibration outcomes have already been seen. The investigator also reported a PEARC’26 temporal replay. This amendment is a historical qualification check informed by those observations. It uses the same six-month historical calibration window, artifact hashes, live-vector distance, incumbent and minute rounding. The fitter takes no pilot input.

For each family and z band, calculate elapsed-time strata of ≤60 s, (60 s, 10 min], (10 min, 1 h], (1 h, 5 h], and >5 h. Elapsed time is a calibration and reporting label only. A job informs k if it exceeds the k=1 allowance and some candidate k could increase that allowance. Include jobs that even the largest k misses. Report all jobs and incumbent shortfalls separately so the filter cannot hide a cap failure.

For each stratum above 60 s, require at least 101 informative jobs. This is a design choice: deleting any one leaves at least 100, enough for one miss at the existing empirical 1% target. For each existing candidate k, require ≤1% shortfalls both on informative jobs and on all jobs in the stratum. Choose the smallest k meeting those limits in all four strata. Require the choice to survive deletion of any single job, with the same 1% limits and at least 100 remaining informative jobs per stratum. The support floor and deletion check address individual influence. They do not establish precision at 1% or independence of repeated jobs.

From the closest band outward, use the running maximum of qualified k. An unqualified band uses the incumbent and all farther bands use the incumbent. The same prediction and cap must therefore receive a nondecreasing allowance with z. For this amended arm clamp minute rounding to the comparison reference so crossing into fallback cannot shorten an allowance when a reference is off the minute grid. Above z=3 use the reference. Use this same arithmetic for fitting and replay. If a whole family falls back, record it as unqualified and retain the incumbent as its comparison. The initial band arm remains available as a labelled historical diagnostic. Report paired shortfalls and total allowance by z and actual duration for the original arms and the amendment. Do not use the pilot or the reported PEARC’26 test to choose new cutoffs after this check.

## Historical result

All nine family-by-z bands failed the duration-support check. The qualified multiplier arm consequently uses the reference on every job for these artifacts. Its result duplicates the incumbent. The December band's independently fitted values remain a diagnostic in the readout, under the existing key `band_multiplier`. The cumulative additive arm remains a candidate for paired assessment. Its calibration performance benefits directly from fitting a maximum error on those same jobs.

| Family and z band | Historical jobs | Jobs lasting >5 h | Informative jobs lasting >5 h |
|---|---:|---:|---:|
| 2DSA ≤1 | 3,254 | 0 | 0 |
| 2DSA (1,2] | 6,878 | 0 | 0 |
| 2DSA (2,3] | 3,216 | 45 | 42 |
| GA ≤1 | 216 | 1 | 1 |
| GA (1,2] | 321 | 8 | 3 |
| GA (2,3] | 253 | 31 | 16 |
| PCSA ≤1 | 0 | 0 | 0 |
| PCSA (1,2] | 52 | 0 | 0 |
| PCSA (2,3] | 115 | 0 | 0 |

At 2DSA z ≤1, 2,917 of 3,254 completed within the 60-second floor, and none exceeded ten minutes. These jobs dilute the all-job shortfall denominator. They do not themselves force a larger k. At PCSA (1,2], the original allowances had five misses at k=1, one at each of k=2, 5, 8 and 12, and zero at k=20. Because allowances are nested, the same one job ruled out all four intermediate values. Removing it would have selected k=2.

| 2DSA historical calibration cell | Jobs | Original band misses | Cumulative misses | Incumbent misses |
|---|---:|---:|---:|---:|
| (1,2], >10 min to 1 h | 295 | 31 | 0 | 0 |
| (1,2], >1 h to 5 h | 17 | 11 | 0 | 0 |
| (2,3], >5 h | 45 | 13 | 4 | 4 |

The four last-cell cumulative misses were also incumbent misses. These are PEARC’27 calibration counts. The investigator's independently reported PEARC’26 replay and any future pilot readout have different denominators.

## Reproduction

From `paper/`, run `python -m pearc27.z_levels --amendment --artifacts models --out rebuilt_amendment.json` with authorized historical inputs. The SHA-256 of the resulting JSON is `c80cfb4616970308801a029ec510c67ed793824a99807cfd4d85b34ed9649830`. The original z table retains its digest. The existing `--z-levels` readout option now includes the qualified multiplier, its per-family status and paired results by actual duration within each z band.
