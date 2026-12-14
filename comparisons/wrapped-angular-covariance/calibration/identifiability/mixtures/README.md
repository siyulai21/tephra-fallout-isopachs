# What can complete circular means establish about fallout volume?

**A plausible limit on decay length can rule out the true volume without contradicting any observed mean.** In one analytical deposit the six inner ring means at ±5% allow 24.00–40.04 km³ if exponential lengths stop at 300 km. The deposit actually contains **50 km³**. Add two more distant rings and the same length assumption becomes demonstrably incompatible with the observations. Permitting lengths to 10,000 km instead gives compatible examples spanning 34.56–454.07 km³ on the eight rings.

This is an [idealized identifiability experiment](PLAN.md). It assumes the true mean thickness around each complete circle is within a deterministic tolerance of its report. It allows any nonnegative mixture of exponential thinning laws for those means. No observer sees individual station values, directional anomalies or maps. These calculations study information and assumptions under unusually complete spatial coverage. They provide no eruption-specific uncertainties or probabilities of alternative deposits.

The [second verification](tangents/) checks every bound with separate elementary arithmetic. The [survey design comparison](minimax/) examines what can be guaranteed before seeing any reports. It keeps two initial numerical failures and their [separate resolution](minimax/refined/). The [slope-only comparison](slopes/) shows which rankings rely on exponential mixing. For individual sites see the [allocation study](bearings/) and the [interval test for fixed reports](POINTS.md).

## Where the volume can hide

Take the diffuse field in layout 191411. Its two contributions have characteristic lengths of 28 and 1,250 km and each accounts for 25 km³. The first six circles span 4.29–122.10 km. The last two at 238.49 and 511.13 km have mean thicknesses of 0.312 and 0.169 cm, respectively. Even the longer survey ends well inside the larger thinning length.

![Four panels show near-extreme feasible thinning curves and their cumulative volumes with six and eight circles at ±5%. Long-range differences in thin material beyond the last ring dominate the total.](examples.png)

The plotted extremes are **attainable examples**, rounded for display. They satisfy every tolerance. The next table pairs them with the longest permitted length, holding the same layout and relative tolerance fixed. The [calculation ledger](conditions.csv) gives inner and outer numerical limits separately.

| Longest permitted length | Six rings, volume in km³ | Ratio | Eight rings, volume in km³ | Ratio |
|---|---:|---:|---:|---:|
| 300 km | 24.00–40.04 | 1.67 | Incompatible | — |
| 3,000 km | 24.00–1,066.20 | 44.43 | 34.56–136.51 | 3.95 |
| 10,000 km | 24.00–4,442.37 | 185.12 | 34.56–454.07 | 13.14 |
| Including zero decay | 24.00–9,746.48 | 406.14 | 34.56–932.68 | 26.99 |

Each reported ratio is a large compatible total divided by a small compatible total. Any single estimate based on these common reports must be in error by a factor of at least the square root of that ratio on one of the two compatible fields. For 10,000 km this is about **13.6** on the six circles and **3.62** with the two extra circles. The statement is conditional on the permitted class. Physical evidence excluding diffuse long-range transport could sharply reduce these factors. The 300 km case illustrates the cost of choosing a short cutoff without that evidence. The zero-decay comparison allows a uniform component over a finite equal-area disk, as a limiting sensitivity.

## All four analytical shapes

Across all 288 conditions there were **232 feasible**, **56 incompatible** and **zero unresolved**. Each condition combines one analytical mean, layout, ring count, tolerance and maximum length. These are related experiments with shared inputs. The counts have no frequency interpretation for real eruptions. The full classification distinguishes the shape of the generating mean, agreement with finitely many reports and agreement with the originating total.

| Mean | Generating law in class | Different class, generating total attainable | Compatible but generating total too large | Incompatible |
|---|---:|---:|---:|---:|
| Single pulse | 72 | 0 | 0 | 0 |
| Forked fan | 72 | 0 | 0 | 0 |
| Secondary peak | 0 | 24 | 0 | 48 |
| Diffuse tail | 54 | 3 | 7 | 8 |

The single pulse and forked fan admit their original laws throughout. Their behavior differs greatly with tight observations. At ±0.5% and 10,000 km, all three eight-ring single-pulse ratios are about 1.01. The fork spans ratios 4.53–7.98 on eight rings and 342–365 with the two outer rings removed. The [exact-observation argument](PLAN.md#exact-observations-illustrate-why-the-number-of-components-matters) explains one distinction. Seven exact means would determine the three-rate fork even against arbitrary mixtures, while six leave room for different volumes. Exact uniqueness alone gives little assurance under finite measurement tolerances.

The complete secondary mean cannot be an exponential mixture in this class. Nevertheless, six rings allow the original total in all ±5% and ±20% cases. At ±0.5% all six-ring cases are incompatible. On eight rings even ±20% cannot accommodate the secondary shape. The eight excluded diffuse conditions all occur on eight rings at the 300 km cutoff. Seven **feasible** diffuse cases under that cutoff rule out the true volume, including one on eight rings at ±20%. A poor model can give an apparently informative range and pass a finite compatibility check.

![The feasible volume ranges relative to the known analytical total vary greatly with the longest allowed length, ring count, pulse shape and reporting tolerance. Crosses denote incompatible means.](ranges.png)

The plot uses outward bounds for every feasible case. The three lines of each color correspond to seeds 72437, 191411 and 333667 in that order from top to bottom. The crosses indicate incompatibility and have no volume coordinate. In the tables, a zero in the longest-length field denotes the limiting case with minimum inverse length zero. The [grouped results](groups.csv) show ranges across layouts.

## How the bounds were checked

For each feasible condition, positive mixtures give the inward limits. Signed linear combinations of the measured means bound the volume over **every** allowed inverse length, including those between numerical search points. A separate signed inequality certifies an exclusion. See the [continuum argument and error controls](PLAN.md#certifying-a-continuum-of-rates). A finite search or an optimizer status alone would not give these guarantees.

* Direct angular averages on the [96 nominal rings](rings.csv) agreed with their rounded inputs to within $4\times10^{-12}$ relative. Independent radial integrations of the [eight constituents](pulses.csv) matched the analytical pulse volumes within $3\times10^{-16}$ relative.
* There were 2,779 proposed rounds and 2,667 verified feasible examples across the search histories. A full replay of these histories checked 79,444 rate segments in directed decimal arithmetic. The largest reported numerical gap at an extremum was $7.01\times10^{-6}$ in units of the larger of 1 km³ and its attainable example, below the $10^{-4}$ target. These margins concern the calculation given the inputs. They do not include error in the measured means beyond the stipulated tolerance.
* All [1,872 nesting comparisons](nested.csv) passed. Increasing the tolerance or admitting longer thinning lengths cannot narrow the permitted range. Requiring additional means cannot widen it. The [full certificate archive](certificates.zip) includes intermediate proposals, final feasible measures or separating witnesses and numerical checks. The [receipt](receipt.json) records the registration, environment, source and table digests. The checked mathematical implications remain subject to implementation errors.

## Reproduce

**Run each search command in a fresh process.** In the pinned SciPy environment, HiGHS retains its initial worker pool. If an earlier default linear program set up several workers, the explicit single-thread request in the mixture search can return status 4 (`HiGHS Status 0: Not Set`). This happened in [the first combined test run](https://github.com/siyulai21/tephra-fallout-isopachs/actions/runs/49280925489). Treat it as a failed numerical proposal. It says nothing about the existence of compatible fields. Inspect the recorded status and rerun in a fresh interpreter before comparing solutions. The [test environment](../../../../../tests/conftest.py) starts with a one-worker control so the order of numerical tests cannot introduce this conflict. The archived scripts and tolerances are unchanged.

The [registered calculation](https://github.com/siyulai21/tephra-fallout-isopachs/tree/a31aedbb88b2bc0497cf79e8cadfad9219c115c7) uses the analytical shapes and reference projection from the [candidate source snapshot](../../RUNS.md#model-snapshots). Prepare the environment and variables in those instructions first. Use the current benchmark drivers with that frozen source. The first command below replays the archived certificates. The rest rebuild the analytical inputs, search and plots in scratch.

~~~sh
(
  cd "$model" || exit 1
  export PYTHONPATH="$model:$root"
  out="$study/identifiability/mixtures"
  python -m benchmarks.wrapped_angular.calibration_mixture_report --output "$out" --verify
  python -m benchmarks.wrapped_angular.calibration_mixtures --work "$work/mixtures" --controls
  python -m benchmarks.wrapped_angular.calibration_mixtures --work "$work/mixtures" --run
  python -m benchmarks.wrapped_angular.calibration_mixture_report \
    --output "$work/mixtures-release" --bundle "$work/mixtures"
  python -m benchmarks.wrapped_angular.calibration_mixture_plot --output "$work/mixtures-release"
)
~~~

The [driver](../../../../../benchmarks/wrapped_angular/calibration_mixtures.py) resumes completed conditions with the same input and source identities. If the search is repeated under another numerical library, the selected witnesses may change. Check them against the original inequalities.

[Inputs](../../../../../benchmarks/wrapped_angular/calibration_mixture_inputs.py) · [Search](../../../../../benchmarks/wrapped_angular/calibration_mixture_solver.py) · [Directed decimal bounds](../../../../../benchmarks/wrapped_angular/calibration_mixture_bounds.py) · [Validation](../../../../../benchmarks/wrapped_angular/calibration_mixture_checks.py) · [Archive replay](../../../../../benchmarks/wrapped_angular/calibration_mixture_report.py)
