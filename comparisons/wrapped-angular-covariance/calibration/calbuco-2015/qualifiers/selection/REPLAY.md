# Reproduce the Calbuco selection comparison

[Result](README.md) · [Source decisions](READINGS.md) · [Design fixed before scoring](https://github.com/siyulai21/tephra-fallout-isopachs/blob/c077fde184f1333ec8675fb4dd569188cc27d40a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/selection/PLAN.md) · [Program](../../../../../../benchmarks/wrapped_angular/calbuco_selection.py) · [Controls](../../../../../../tests/test_calbuco_selection.py)

**Contains data supplied by UKRI.** [Sources and Open Government Licence](../../sources/README.md) · [Mingari et al. v1 and CC BY 4.0](../../ledger/REPLAY.md)

## Check the result without a fit

The [eight-site](signed.csv) and [ten-site](extra.csv) tables cover all 256 and 1,024 possible sign patterns. In each integer mask, bit 0 refers to S3 row 11, then bits 1–7 to rows 19, 21, 22, 23, 32, 48, 53. Bits 8 and 9 add rows 20 and 27. A set bit means above in `above_mask` and disagreement in the two `opposed` columns. The observed pattern is 209 and its disagreement mask is 253. Each row also gives the estimated probability, smallest absolute gap from the 0.25 cutoff after updating, and the upper bound on omitted pattern mass divided by estimated retained mass.

From the repository root, this standard Python check recovers the primary ratio and two exploratory controls added after scoring. It prints 104.63, 8.00, 1.00 and 462.28, 119.17, 4.41 respectively. With $m$ disagreements among $d$ reports, a uniform panel of seven has $\binom{m}{7}$ successful choices among $\binom{d}{7}$. Counting only the first eight keeps the full ten-site fit and changes eligibility alone.

~~~sh
python -IS - <<'PY'
import csv
from math import comb
from pathlib import Path

folder = Path("comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/selection")
for case, d in [("signed", 8), ("extra", 10)]:
    with (folder / (case + ".csv")).open() as f:
        rows = [(float(r["probability"]), int(r["opposed_refit"])) for r in csv.DictReader(f)]
    named = sum(p for p, m in rows if m & 253 == 253)
    any_seven = sum(p for p, m in rows if m.bit_count() >= 7)
    first_eight = sum(p for p, m in rows if (m & 255).bit_count() >= 7)
    random_panel = sum(p * comb(m.bit_count(), 7) for p, m in rows) / comb(d, 7)
    print(case, any_seven / named, any_seven / random_panel, any_seven / first_eight)
PY
~~~

## How every map is updated

Use natural log thickness. Condition on the 197 background records $B$. Fix the continuation from all sites in the roster. Screen only on $B$. Draw the retained mixture and complete the 60 intervals with the [regional correction](../../../../../../src/empirical_isopach/models/wrapped_angular/conditioning.py). Conditional on each completion, form a joint Gaussian for smooth levels $S$ and measured levels $Y$ at all eligible sites, subtracting their respective log thresholds. The cross covariance uses the smooth kernel. Measurements also include a local kernel and independent noise. Preserve the likelihood's diagonal stabilizers of $10^{-9}$ everywhere and an additional $10^{-11}$ for censored observations.

Write $Y=\mu_Y+Lz$ for lower triangular $L$ and independent standard normals $z$. At step $i$ let $a$ be the conditional mean given earlier innovations divided by $L_{ii}$. Branch into both signs. Multiply the weights by $\Phi(-a)$ and $\Phi(a)$ and sample the corresponding truncated normals using one shared uniform. Reuse that depth's uniform across sibling paths. This integrates rare signs without waiting for an entire survey to hit the event. With $D=\mathrm{Cov}(S,Y)L^{-T}$, the conditional smooth means are $\mu_S+Dz$ and the remaining covariance is $\mathrm{Var}(S)-DD^T$. Integrate each smooth crossing analytically there.

For every pattern $h$, estimate its mass $q_h=P(h\mid B)$ and the joint mass $J_{hi}=P(h,S_i>0\mid B)$. After refitting, the smooth probability on the reported side is $J_{hi}/q_h$ for above and its complement for below. This updates both the latent depths and the relative weights of the mixture components for each pattern. Holding the map fixed uses $P(S_i>0\mid B)$ instead. Summing $q_h$ over the corresponding patterns counts each survey once, even if many choices succeed. Conditioning on four above divides the two restricted sums by the mass of all four-above patterns, about 0.231 and 0.233. No reporting quota enters the likelihood.

## Numerical checks

[Eight-site receipt](signed.json) · [Ten-site receipt](extra.json) · [Screen calculation](../../../../../../benchmarks/wrapped_angular/calbuco_screen.py) · [Earlier bound derivation](../withheld/SCREEN.md)

The receipts include input, plan, engine, background, ordered support, prior and table digests. The background matches across rosters. The shape prior changes with the continuation. The first four scrambles use the listed order and the other four reverse it, so order differences also include simulation variation. Use the recorded Sobol seeds for the background and NumPy's default generator seeded by the triple of seed, power and 39139 for the branches. Pool in proportion to background evidence, then classify.

| Check | Eight | Ten |
|---|---:|---:|
| Retained components of 225,792 | 933 | 928 |
| Largest absolute change in log probability or ratio between powers | 0.00274 or less | 0.00208 or less |
| Largest fine log range among scrambles | 0.0218 | 0.0299 |
| Smallest gap from the classification cutoff | 0.24995 | 0.24980 |
| Largest estimated shift allowed by the omitted components, probability scale | 0.000512 | 0.02345 |
| Largest corresponding absolute log shift of the tail probabilities or ratio | 0.000455 | 0.000400 |

Both background checks passed, with maximum expectation propagation residual just under the $3\times10^{-6}$ limit. The largest log difference between order groups was below 0.006. All individual classifications matched the pooled ones. Thus each pooled ratio lies between its constituent ratios, weighted by the corresponding named-event masses. Even reducing each pooled ratio by its whole log range and the screening allowance leaves a factor above 87. Conditioning the observed pattern on row 19 below gives $3.8153\times10^{-14}$ at power 14, within 0.0015 log unit of the [earlier likelihood ratio](../withheld/ratio.json).

**Component screening.** Use the earlier box tangent on $B$. Apply a separate tilt for each sign pattern, equivalently allowing signed coordinates in the original basis. Bound each log box factor by $x^2/6$. For a component with background log bound below −70 relative to the retained proposal normalizer, charge its entire background bound to every pattern. These charges sum to less than $6\times10^{-28}$ in each study. Rescale by the evidence correction. If omitted mass for a pattern is bounded by $u$, the side probability can move by at most $u/(q_h+u)$. Check the background similarly. Where the classification is stable, sum the caps for each event and its denominator, also bounding either by total omitted background mass. For a retained mass $p$ and corresponding cap $b$, the log increase is at most $\log(1+b/p)$. The larger of the two allowances bounds the absolute log change of a ratio.

**Simulation is separate.** An independent reviewer found 369 and 356 retained components received no draw over the eight fine scrambles. Together they carry 0.0691% and 0.0638% of their proposal distributions. In an exploratory check, treating these components as absent and adding their entire bounds against the pooled estimates gives possible log shifts below 0.033 and 0.029. These calculations use estimated denominators. They bound component contributions under the model. They cannot bound Monte Carlo error, rounding or geological uncertainty. Avoid interpreting tiny smooth-side probabilities as precise measurements.

## Replay from a full checkout

Use the [tested environment](../../../../../../requirements-tested.txt) at the study revision. Each roster takes a fresh output directory. An interrupted roster can be repeated separately. The two runs took about 30 and 94 seconds with one arithmetic thread each. Check flags, event counts, results and diagnostics. Small differences in the final digits can arise across machines.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
dest=$(mktemp -d)
python -m benchmarks.wrapped_angular.calbuco_selection signed --output "$dest/eight"
python -m benchmarks.wrapped_angular.calbuco_selection extra --output "$dest/ten"
python -m pytest -q tests/test_calbuco_selection.py tests/test_calbuco_withheld.py tests/test_calibration_calbuco_ledger.py
python -m benchmarks.wrapped_angular.calbuco_screen > "$dest/previous.json"
cmp "$dest/previous.json" comparisons/wrapped-angular-covariance/calibration/calbuco-2015/qualifiers/withheld/screen.json
~~~

The previous screening result reproduced byte for byte here. Tests include independent probabilities, all four signs of correlated bivariate normals with trivariate crossing probabilities, explicit enumeration of every panel of seven, reflected tilts and the strict decision boundary. In a control where $S$ is normal with mean −1 and variance 1 and $Y$ adds independent standard normal noise, learning $Y>0$ raises the smooth exceedance probability from 0.159 to 0.451, reversing the disagreement.

To check the original [workbook editions](../../sources/README.md), set `WORKBOOKS` to the authorized external directory with both files. These commands read the cached values and rebuild the field comparison. The first checks 163 rows and the second all ledger tables. The numerical runs alone use archived transcriptions.

~~~sh
python -IS benchmarks/calbuco_thresholds.py --workbooks "$WORKBOOKS"
python -m benchmarks.wrapped_angular.calibration_calbuco_study --verify --workbooks "$WORKBOOKS"
~~~

### Check source identity across projection releases

The first automated checks on [PR 230](https://github.com/siyulai21/tephra-fallout-isopachs/pull/230) rejected both numerical background hashes. Substituting pyproj 3.7.2 with PROJ 9.5.1 for pyproj 3.8.0 with PROJ 9.8.1 in the reference environment reproduced the exact mismatch. Of 394 projected coordinate entries, 344 differed by at most $6.38\times10^{-12}$ km. All other background arrays matched. The original CSV bytes were identical.

The tests now authenticate the survey bytes and the 197-row background separately, including its header and original row order. Background SHA-256 is `37d708f55ce4ff7c538eacd29089926902e7c3990526dbabe07b3aa5988e50c9`. They also project those rows separately in the current environment and require exact numerical agreement with the subset of each survey. The reference numerical fingerprint stays in both receipts. For byte comparisons use the reference stack.

Rerunning both rosters with only pyproj changed preserved the retained component identities and all 1,280 disagreement masks. Every pattern probability, tail estimate and ratio differed by less than $5 \times 10^{-12}$ in relative terms. Neither the program nor the reference results changed to resolve the test failure.

## Separate likelihood calculation

A specialist saw the design and the existing engine, with no access to the new estimates or branching implementation. They fitted the same 197-site support separately to the historical signs and each single reversal. After seeing that reversing row 19 produced eight disagreements, we extended that check to all single reversals of 211. The 16 distinct full patterns include all nine contributors found by enumeration. The other 18 fits covered background, both directions of row 19 and 15 seven-site subsets. All passed regional checks with four scrambles each at powers 13 and 14. The largest log discrepancy when adding the probabilities of complementary branches was below 0.000074. The specialist's local manifest SHA-256 was `ba58e76d93b046fdde0287c895f8a456facdfd37238e76589aff2c688a0822ab`.

All 16 classifications matched and their pattern probabilities agreed to within 0.003 log unit at power 14. Some individual smooth-side log probabilities at rows 11, 21 and 48 varied by more than 0.1 across scrambles, reaching a range of 1.378. Those variations were far from the cutoff. Among the nine contributing patterns the largest pooled probability on an opposed side was under 0.000037. The smallest on an agreeing side exceeded 0.99999. Damage to the precision of an extreme smooth tail does not alter this binary comparison.

Run this shorter check of the nine contributing masses with the same seeds. The director repeated it separately. Expect ratios of 105.008 and 90.864 in about 51 seconds. It uses the same input, support, prior and engine. The likelihood of each entire survey is integrated separately from that of the background. It cannot establish eligibility, check the ten-site arm or recover the actual field procedure.

~~~sh
python - <<'PY'
from dataclasses import replace
import numpy as np
from benchmarks.wrapped_angular import calbuco_selection as t
from benchmarks.wrapped_angular import calbuco_withheld as h

def log_z(model, i):
    z = h.evidence(model, prior)
    corrections = [h.regional.correction(model, 14, 3019017 + 100*i + k)[2] for k in range(4)]
    return z + h.log_average([r["log_evidence_correction"] for r in corrections])

with h.using_numerics("accelerated"):
    data, keep, take = t.split("signed")
    train, _, prior, _ = t.prepare("signed")
    base = log_z(train, 0)
    masses = {}
    for i, code in [(1, 209), (3, 211), *enumerate([210, 215, 219, 195, 243, 147, 83], 20)]:
        signs = data.lower_censored.copy()
        signs[take] = [bool(code & (1 << j)) for j in range(8)]
        model = h.expand(train, replace(data, lower_censored=signs), keep, prior)
        masses[code] = np.exp(log_z(model, i) - base)
    print(sum(masses.values()) / (masses[209] + masses[211]))
    print(sum(v for c, v in masses.items() if c.bit_count() == 4) / masses[209])
PY
~~~
