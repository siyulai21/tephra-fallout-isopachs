# Does an angular gap suggest faster thinning?

**Historical comparison.** Reproduce the retired methods at the [pinned pre-cleanup revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c00cc436ec2b43e17f998d075ac5e4f38ca95a0f). See the [paired retirement review](../../../docs/methods/model-retirement.md).

## Frozen development test

Start from the 37 accepted surveys and the signed split identities in `d6544b9b`. Vesuvius 1631 motivated this candidate. All these eruptions have been seen before. Compare only with the default wrapped model. Treat both held-out prediction and [geological review](../../../docs/ADDING_METHOD.md) as necessary for adoption. No tuning on the results or replacement of signed maps in this experiment.

**Hypothesis.** Positive sections may become sparse on a steeply thinning flank. Test a directional prior that can be contradicted by actual thickness observations. It is a hypothesis about the survey, not an observation of wind. The prior uses training bearings alone to identify missing angles. Neither radial truncation nor a shoreline creates an angular gap. Never insert zeroes or infer a limit from an unvisited site.

- Split the circle into 24 equal arcs. Sample six midpoints per arc. Each is supported fully within 7.5° of a training bearing, with a raised cosine falling to zero at 22.5°. Use only the nearest bearing so duplicate records and repeated stations along a ray cannot fill a sector. Use the mean unsupported fraction per arc, smooth with weights ¼, ½, ¼ around the circle, and subtract the smallest value. Call the resulting deficits q. A uniform pattern or complete coverage reproduces wrapped exactly. A few observations down the middle of a broad gap can still leave high deficits nearby.
- Let s be the median radius of distinct noncentral training positions, floored at 3 km. It sets the radial scale of the change only. Write t = r²/(r² + s²). Smooth q with normalized circular weights proportional to exp(4 cos Δ) to get G. At the antipode suppress directional effects with the usual Earth taper.
- Subtract log(4) t G from the wrapped log mean. This prior can remove up to two doubling levels. Attenuate the wrapped angular residuals by 1 − t G to limit the reflection of a thin flank into an unvisited opposite lobe. Preserve the radial terms.
- Add a Gaussian angular residual with unit variance, using independent normal coefficients on the same knots and weights proportional to exp(9 cos Δ) normalized in Euclidean norm. Its standard deviation is the quadrature sum of log(4) t G and log(2) max(q) 4t(1−t). This lets thin or thick sites bend the flank under the original likelihood and gives extra angular resolution near the survey radius. Full compensation of the directional mean is within one standard deviation. The scales of one and two doubling intervals are experimental prior choices. Fit every observation once, retaining bounds, residual scatter and the original transport mixture.

## Checks fixed before fitting

1. Use all 312 geographic, quadrant and distal holdouts. Compare measured log scores, measured central 50% and 95% coverage and separate minimum, upper and interval event scores. Average rows per eligible fold, then folds per eruption, then eruptions equally. Require improvement in measured geographic score without worse directional transfer or loss of calibration. Flag any numerical failures. Check the full and withheld survey geometry separately.
2. Compare every level at all three scales against the signed wrapped grids. At Vesuvius check whether 4, 8 and 16 cm follow the eastern field group, the northern minima and Nola, and whether the southern and western extensions diminish. Compare gap mass, check the tail and omit T97, T11bis and Monticchio separately. Check Aira's thin western beds, El Chichón's southwest lobe and exact fallback for the full Tajogaite survey.
3. Use the repository calibration fields (single, circular and forked), seed 72437, first five rings and 0.4 log scatter. Use the full design, hide a 90° downwind sector or keep just two sites on the opposite flank. Check latent log errors and excess and missed inclusions at 1–1,024 cm on 36 bearings and four equal-area radii per annulus out to 480 km. Test the same geometry with thin versus thick flank anchors. Failure to recover concealed fallout or artificial narrowing of circular deposits counts against adoption.

## Decision

**Keep this predictor experimental.** The [catalogue comparison](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5b8efd33623ac9705c0a951ffea4dbf93dd5b3dc/comparisons/README.md#sparse-flank-experiment) fails both adoption tests. In particular, the gain at Vesuvius in the east costs real beds to the northeast. A sparse sector containing thin sections carries useful information, but a blank sector can conceal the main lobe.

The angle calculation is independent of distance. The added variance near the survey radius can affect even well-sampled directions when another flank is sparse. A uniform pattern in the specification means equal **smoothed deficits**. With eight rays spaced 45° apart, turning the design by 3° changes max(q) from 0.125 to 0.171. Knots and probes are discrete. This method is sensitive to rotation and its chosen angular bandwidth. The second variance term is global in bearing. A posterior improvement cannot be attributed to the thinning penalty in isolation.

## Does sparse coverage coincide with thin beds?

This exploratory check followed the frozen comparison design. It uses the complete survey to describe the sites. Its indicators never enter model fitting. At each measured location, count distinct noncentral locations in a 90° sector centred on its bearing. Call it sparse if at most 10% of all off-vent locations lie inside, including the focal location and locations with bounds. Compare measured thickness only, using median log cm for coincident measurements. Require at least five measured locations outside the sector with radii from r/1.5 through 1.5r. A bed is unusually thin if it is at least one doubling below their median on the log scale.

- Of 1,765 eligible locations, 53/63 in sparse sectors were thin, versus 449/1,702 elsewhere. Two sparse beds were at least twice the peer thickness. A sparse location can also be thick.
- Giving each of the 18 eruptions with both groups equal weight gives 68.5% versus 24.2%. The contrast is positive for 13, negative for four and zero for one. Removing any one eruption leaves a difference of 41–49 percentage points.
- Changing one choice at a time to 60° or 120° total width, 5% or 15% occupancy, or radius factors of 1.25 or 2 gives differences of 32–53 points across 9–26 paired eruptions. These comparisons reuse stations and neighboring windows. Sampling, preservation, unit scope and changing wind can all affect them. No station can be selected inside a completely empty sector.

For each accepted edition, use the [review command](README.md#run-a-comparison) and read `survey.flank_contrasts.measured_comparisons` in `support.json`. Equivalently, the following code returns the two fractions and the geographic scores for the sparse subset. Restricting it to thin observations conditions on the answer and is descriptive only.

```python
import numpy as np
from empirical_isopach.core.audit import audited_data
from empirical_isopach.core.earth import EarthDomain
from empirical_isopach.core.numerics import using_numerics
from empirical_isopach.models import registry
from empirical_isopach.models.benchmark import scores
from empirical_isopach.models.review import flank_contrasts
from empirical_isopach.models.wrapped_angular.validation import partitions

def check(record):
    data, meta = audited_data(record["path"])
    lat = meta["vent_lonlat"][1]
    rows = flank_contrasts(data, EarthDomain.wgs84(lat).axis_scale)["measured_comparisons"]
    def fraction(sparse):
        group = [r["log_ratio"] <= -np.log(2.) + 1.e-12 for r in rows if r["sparse"] == sparse]
        return np.mean(group) if group else np.nan
    ids = [i for r in rows if r["sparse"] for i in r["row_ids"]]
    result = {}
    with using_numerics("accelerated"):
        for name in ("wrapped-angular-covariance", "sparse-flank"):
            losses = []
            for _, train, test in partitions(data, meta, record["path"], "geographic"):
                test = test.subset(np.isin(test.row_ids, ids))
                if train is not None and len(test.xy):
                    losses.append(scores(registry()[name].fit(train, lat), test)["measured_nll"])
            result[name] = np.mean(losses) if losses else np.nan
    return fraction(True), fraction(False), result
```

## Known deposits and missing sectors

Use [calibration_design.layout](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/calibration_design.py) with the frozen seed. Keep the first 60 stations, add its log scatter to the true log thickness, and treat all as measured. For the circular control set the single pulse concentration to zero. Sum pulses in thickness units for the fork. Use bearings relative to the layout rotation, with the sector centre at 0° for the single and circular fields and +30° for the fork. In the hidden experiment drop everything within 45° of the centre. In the sparse experiment drop everything within 45° of its opposite except the central spoke on rings two and four. Fit separately after each deletion. Both designs use the original noise realization.

Probe every 10° starting at the layout rotation, at four midpoints equally spaced in squared radius in each annulus bounded by 0, 5, 10, 20, 40, 80, 160, 320 and 480 km. In the affected quadrant only, count missed and excess inclusions of the latent median at the eleven doubling levels. Each point contributes once per level. These are correlated decisions with equal weight per annulus, independent of annulus area. MAE averages absolute errors in natural-log cm. Entries run from wrapped to sparse flank.

| Field and quadrant | True inclusions | Missed | Excess | MAE |
|---|---:|---:|---:|---:|
| Circular, hidden | 1,584 | 0 → 34 | 106 → 47 | 1.313 → 1.181 |
| Single, hidden | 1,910 | 27 → 231 | 182 → 17 | 1.370 → 1.296 |
| Fork, hidden | 1,908 | 157 → 240 | 241 → 117 | 1.151 → 1.061 |
| Circular, two retained | 1,584 | 0 → 3 | 61 → 48 | 1.194 → 1.186 |
| Single, two retained | 520 | 0 → 0 | 46 → 45 | 1.016 → 1.164 |
| Fork, two retained | 667 | 103 → 96 | 119 → 102 | 1.319 → 1.173 |

Complete designs changed whole-grid MAE by less than 0.002 each. Hiding a lobe reduced excess inclusions but missed real fallout even in the circular control. The fork with two observations improved, while the single pulse had worse log error in that same design. One noise realization establishes counterexamples only. [Tests](../../../tests/test_sparse_flank.py) also hold positions fixed while reversing the thickness contrast.
