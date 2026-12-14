# Does separating volume from shape make a real distal lobe easier to miss?

**It can when observations stop short of the lobe.** In three synthetic surveys of a 121.31 km³ deposit, measuring only the inner six rings gave a 44.55–45.21% chance of selecting the wrong shape under a shared amplitude prior. Giving volume its own reference prior raised that risk to **60.46–63.24%**. With all eight rings, the corresponding risks were 18.72–23.15% and 20.41–25.47%. The risk of misclassifying the smaller deposit moved in the opposite direction. Moving the prior centres 100-fold higher reversed the trade-off.

This is a [registered development test](PLAN.md) of two fixed possible shapes. It uses public synthetic geometry, **no realized survey readings** and no protected scores. The true generating amplitude is fixed. The percentages integrate over hypothetical independent log reading errors for each layout. They describe neither the frequency of these shapes in nature nor the performance of the production model. The [earlier physical check](../README.md) still matters. Reducing the probability of extreme volumes at Enco and preserving sensitivity to a diffuse tail are different objectives.

![Paired risk change for each true deposit, surveying pattern and prior shift](paired.svg)

The [paired changes](paired.csv) compare the two decisions on the same reading vector. Each end marker is one calculation. Ranges give minima and maxima over three deterministic layouts. They carry no sampling confidence level. The lower panel uses a wider horizontal scale.

## How the survey matters

The two fields share a compact lobe. The diffuse exponential scale increases from 1,250 to 2,500 km at fixed central amplitude. The resulting [full finite-disk integrals](../../calibration/identifiability/alternatives.csv) are 50 and 121.31 km³. The inner 72 points miss most of the difference. A different set of 72 retaining distant stations gives a much smaller penalty. For the broad truth, that penalty is 2.15–2.86 percentage points with random omissions and 2.16–2.85 with the specified sector omitted.

| Layout | Inner 72, broad truth | All 96, broad truth | Inner 72, smaller truth | All 96, smaller truth |
|---|---:|---:|---:|---:|
| 72437 | +18.03 | +1.69 | −17.08 | −1.59 |
| 191411 | +15.91 | +1.87 | −15.06 | −1.76 |
| 333667 | +16.17 | +2.32 | −15.32 | −2.18 |

Entries are percentage point changes in wrong-shape probability at the reference prior. Each positive change under the broad truth falls when adding the two outer rings. All six have the same sign. For the [equal-truth average](risks.csv), the inner six rings have 44.64–45.29% error with a shared amplitude and 45.06–45.77% with independent volume. Averaging thus hides a change of more than 15 points under **each** truth. The worse of the two conditional risks rises from 44.72–45.38% to 60.46–63.24%.

The oracle knows the two absolute amplitudes. Its inner-ring error is still 44.17–44.86% for either truth, falling to 15.02–19.61% with all rings. A shared anchor at the geometric mean instead of the smaller integral gives inner-ring broad-truth errors of 44.54–45.19%. The [per-rule records](repeated.csv) preserve expected log odds and both conditional error probabilities.

## What changes in the inference

Give shapes 0 and 1 equal prior probability. Write $m_s$ for the log thickness in centimetres, $V_s$ for the integral in km³ and $a$ for a fitted additive shift to log thickness. The corresponding log volume is $\log V_s+a$. A unit change in $a$ changes log volume by one. In the shared model $a$ has density $g(a+\log V_0)$ whichever shape is selected. In the independent-volume model it has density $g(a+\log V_s)$. The [same 24-component mixture](../priors.csv) defines $g$ in both cases. This changes the prior for the second shape alone. The shared prior is a matched scientific control.

For $d=m_1-m_0$, $x=y-m_0$, independent log errors of SD 0.40 and $h$ equal to $g$ convolved with the sample mean error, the log odds are

$$
\frac{(d-\bar d)^\top(x-d/2)}{0.40^2}+\log h(\bar x-\bar d+c_1)-\log h(\bar x+c_0).
$$

Here $c_s$ is the prior anchor in the argument of $g$. The residual term and the mean error are independent normals under either fixed truth. We integrate the conditional decision probabilities over a **common** mean error. For the broad truth on the inner rings the shared expected log odds are only +0.028 to +0.037. Changing the anchor subtracts about 0.108, enough to change the preferred shape on many surveys. With all rings the same subtraction leaves +0.965 to +1.464. Expected log odds alone do not determine error probabilities.

The shift in log odds depends on the density near the data. Moving **all** prior centres down by a factor of 100 raises the inner-ring penalty to 38.09–41.41 points. Moving them up by 100 gives −6.80 to −5.96. This sensitivity is consistent with the [shift theorem](../ORDER.md), which concerns volume quantiles and does not rank shapes.

| Alternative scale | Alternative integral | Inner 72 | All 96 |
|---|---:|---:|---:|
| 625 km | 31.25 km³ | −3.68 to −3.19 | −0.21 to −0.11 |
| 1,875 km | 80.78 km³ | +12.11 to +13.76 | +1.58 to +2.02 |
| 2,500 km | 121.31 km³ | +15.91 to +18.03 | +1.69 to +2.32 |

Each row is a separate two-shape comparison against 50 km³, with the alternative true and the reference prior. The changes in percentage points favour the smaller integral in these examples.

## What a reporting threshold can hide

Now hold every reading at its generating **mean log thickness** on the full eight rings, with the 121.31 km³ shape true and the independent reference prior. Record the exact log readings, then use only upper limits for readings below 0.2 cm, then also use lower limits for readings above 100 cm. An upper limit contributes a Gaussian lower tail and a lower limit the opposite tail. Keep the locations. The posterior probability of the broad shape changes as follows.

| Layout | All exact | Below 0.2 cm bounded | Both limits | Upper and lower counts with both limits |
|---|---:|---:|---:|---:|
| 72437 | 81.22% | 32.09% | 28.33% | 20 and 28 |
| 191411 | 78.48% | 40.27% | 39.28% | 19 and 26 |
| 333667 | 72.42% | 40.61% | 38.61% | 17 and 27 |

These [1,728 fixed profiles](profiles.csv) include both shape probability and the probability of volume above 100 km³. For example, in the first row with both limits the two are 28.33% and 28.31%. The fitted amplitude can move an integral across the threshold while the label stays fixed. This can also happen in the 31.25 and 80.78 km³ controls where neither generating volume exceeds 100. A known-amplitude oracle gives exactly zero in those two comparisons. Empty tails are represented by `-inf` in the log columns. Compare evidences only within a common reporting rule and data vector.

These examples **do not estimate the probability of an error under repeated censoring**. Even if the generating law is exactly right, censoring a vector of mean log readings does not produce an average survey. The count of reported limits and identities of sites with exact readings will vary with measurement noise. The [completed paired comparison](reporting/README.md) applied the limits to noisy readings. With all eight rings it found a 27.26–31.79% miss rate for this broad shape under the 2 mm rule despite an incorrect choice on all three fixed profiles. Discarding weak readings or substituting their detection limits changes the experiment.

## Checks and independent critique

The [design](PLAN.md) was stored at [abc78b48](https://github.com/siyulai21/tephra-fallout-isopachs/tree/abc78b486983fe4a6f8e7388fc970c6df4382186) before calculating the new odds. [Inputs, code hashes, orders and roster](receipt.json) · [Numerical comparisons](checks.csv) · [Independent reconstruction](review/README.md)

* The repeated-survey calculations use split Gauss–Legendre rules of orders 16 and 32, over the mean error within 14 standard deviations. They condition on the residual contrast analytically. No tie occurs with positive probability for these shapes. One direction of switching rounds to zero in each comparison. Strict log concavity makes the sign change unique. The independent check places it beyond 14 standard deviations in every case. The omitted direction has probability below $7.8\times10^{-45}$ on this argument. It need not be mathematically zero.
* For each fixed profile we first condition the Gaussian mixture on the exact readings. We integrate the remaining bound probabilities against that mixture on each side of the volume threshold. The [direct calculation](../../../../benchmarks/wrapped_angular/volume_diffuse_direct.py) integrates the prior times the likelihood separately. For layout 72437 it checks both unshifted principal models, all masks, both truths and all three pairs and reporting rules. Log tail probability differences are at most $5.7\times10^{-14}$. Blank direct profile checks indicate the other two layouts.
* The [tests](../../../../tests/test_volume_diffuse.py) include identical shapes, a constant offset, reversed limit direction, no exact readings and an extreme threshold. The study checks label swaps, reparameterization and both oracle error limits. The independent full-vector calculation reproduced all paired probabilities and changes within $3.81\times10^{-14}$. These are consistency checks in floating point. They cannot exclude errors common to the design or guarantee performance for another field.

## Reproduce or resume

From the repository root, the figure check needs only the Python standard library. A calculation needs the [tested dependencies](../../../../requirements-tested.txt). The [driver](../../../../benchmarks/wrapped_angular/volume_diffuse_study.py) writes one unit per alternative scale and layout. Keep the work directory for interruption recovery. It verifies the design, numerical environment, roster and hashes before accepting old units. Use a new work directory if any of those change. The final output path must be absent.

~~~sh
python -IS benchmarks/wrapped_angular/volume_diffuse_figure.py
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m pytest -q tests/test_volume_diffuse.py tests/test_volume_diffuse_figure.py
where=$(mktemp -d)
python -m benchmarks.wrapped_angular.volume_diffuse_study --work "$where/units" --only 2500-72437
python -m benchmarks.wrapped_angular.volume_diffuse_study --work "$where/units" --verify
python -m benchmarks.wrapped_angular.volume_diffuse_study --work "$where/units" --output "$where/tables"
~~~

Expect 36 mask checks, 576 repeated-survey rules, 288 two-truth risk summaries, 216 paired choices and 1,728 fixed profiles. Preserve failures. Do not substitute a historical survey draw to reproduce this calculation.
