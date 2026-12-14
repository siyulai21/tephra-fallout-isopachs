# The Borshchevo wall exceeds the forecast across its assumed location range

[Prior evidence](../campanian/) · [Plan](PLAN.md) · [Source amendment](SOURCE.md) · [Location proof](ENVELOPE.md) · [Reproduce](REPLAY.md)

The Campanian Ignimbrite wall at Borshchevo 5 in southwest Russia records **12 cm** of ash. The held-out model's central 95% interval for a bed at that location ends at **0.775 cm**. If the wall lies anywhere within 1 km of the mapped site, the upper endpoint is at most **0.8062 cm** under the fixed fitted model. Even 1 cm exceeds that limit. The uncertainty in position tested here cannot explain this discrepancy.

The wall was selected **after** seeing its extreme forecast error. The result concerns this exposure and one training set. It cannot estimate coverage at other deposits, identify the reason for the miss or show that the field thickness at deposition was 12 cm.

![Borshchevo 5 wall thickness is far above either interval. Moving the test site to 32 positions around the estimated location changes the upper bed endpoint by less than 0.22 percent.](wall.png)

## What would count as a covered reading?

At the reported position a preserved-bed thickness between 0.0000490 and 0.7751 cm would lie inside the central 95% interval, subject to rounding. The lower endpoint is extremely thin. To treat this wall as a high miss we only need the upper endpoint. The ratio of the 12 cm reading to that endpoint is 15.48 at the nominal site and at least 14.88 throughout the tested disk. [Forecast quantiles](quantiles.csv) give the corresponding values for all 33 positions and the continuous bounds.

| Quantity in cm | Bed reading | Latent regional thickness |
|---|---:|---:|
| Nominal 2.5th percentile | 0.00004903 | 0.00006428 |
| Nominal median | 0.01214 | 0.01243 |
| Nominal 97.5th percentile | 0.77512 | 0.50869 |
| Upper endpoint across the 33 positions | 0.77346–0.77678 | 0.50769–0.50968 |
| Enclosure of upper endpoints over the disk, rounded outwards | 0.74526–0.80619 | 0.48947–0.52868 |
| 12 cm divided by the nominal upper endpoint | 15.48 | 23.59 |
| Lower limit on that ratio over the disk | 14.88 | 22.69 |

Both forecasts use the same fitted posterior. The bed forecast includes the model's spatial and independent preservation terms. The regional forecast removes those terms at the prediction site. A preserved reading directly tests the bed forecast under its assumptions. Its comparison with the latent regional distribution is a sensitivity check because preservation may change local thickness.

The southwest wall X218–Y46 has contacts at 2.70 and 2.82 m in unit 6b in [Lisitsyn's profile, Fig. 3](https://www.researchgate.net/publication/288265110_Cultural_layers_of_Kostenki14_and_Borschevo5_sites_connected_with_layers_with_tephra). The [earlier audit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/data/audits/Campanian-Ignimbrite/occurrence-review/README.md#L30) distinguishes thin lenses and frost tails from these contacts. Other exposures include [a 15 cm bed](https://doi.org/10.1016/j.jvolgeores.2007.10.007), [usually 5–20 cm and locally less than 1 cm](https://doi.org/10.1016/j.jhevol.2008.08.018), and an excavation maximum of 25 cm. None is a second measurement at the specified wall.

| Interpretation | Outcome at each tested position and under the disk bounds |
|---|---|
| Fixed thickness of 1, 5, 12, 15, 20 or 25 cm | Above the 97.5th percentile for both predictions |
| A thickness somewhere from 5 to 20 cm | Always above that endpoint |
| A positive thickness less than 1 cm | Below, inside and above the interval are all possible |
| A positive thickness no greater than 25 cm | All three outcomes remain possible |
| Omit the target | No score. The reading was already absent from training. |

These [threshold](cuts.csv) and [range](intervals.csv) comparisons treat the source statements literally. A report of less than 1 cm has no positive lower limit. It is insufficient to classify a miss, even though 1 cm itself is high. The possibilities in this table are attained for some thicknesses at every sampled position. Over the continuous disk, the bounds also leave the entire central interval below 1 cm and the lower endpoint strictly positive. The numerical CDF sensitivity does not change these distinctions.

## How much does moving the wall matter?

The estimated point, 51.343° N, 39.122° E, refers to the approximate B5/B6 archaeological parcel. Its WGS84 distance from the vent is about 2,241 km. The radius in the axis-adjusted projection used by the model is 2,229.27 km. [Coordinates and distance checks](locations.csv) separate those conventions.

At each of 16 compass bearings, change only the test coordinate by 500 m or 1,000 m. The 97.5th percentile for the bed changes by −0.215% to +0.215% across these 32 alternatives, rounded outwards. The largest sampled decline is northward and the largest increase southward. The [continuous calculation](ENVELOPE.md) covers all intermediate points using a 1.10 km disk in the projected coordinates. It permits conservative, simultaneous component changes that one real location need not attain. Neither calculation determines the true location or assigns probabilities to possible locations.

At the nominal site the predicted probability of a reading at most 12 cm is 0.9996199454. The lower CDF bound over the disk exceeds 0.99958. Even for 1 cm that lower bound exceeds 0.9807. As an independent check, the original 12 cm probability and the model's minimum bed error variance alone imply an upper endpoint no greater than 8.904 cm at the nominal site by the [Gaussian mixture inequality](PLAN.md#test-quantities). That coarse argument is sufficient at 12 cm. It cannot decide the 1 cm comparison.

## Why the historical replication matters

This is [Campanian geographic fold 3](../campanian/crosswalk.csv), with 130 training rows, 35 excluded by the spatial split and 55 held out. Of the 21 measured sites beyond the maximum training radius, 20 exceed the archived interval. Most are anonymous compiler entries. The Borshchevo wall was the one individually logged named land bed with a high miss. Its preservation history and the shared compilation remain relevant even after checking the numerical prediction.

The catalogue source at the [archive revision](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) initially failed the engine-hash check. We recovered a matching [earlier source](https://github.com/siyulai21/tephra-fallout-isopachs/tree/4fcad0315a1d591d52abdaba7d6ad77aa357c3fe), preserved the [failed assumption](SOURCE.md) and ran both versions. Production requested crosswind polar directly. The archive version's local-direction request fell back to crosswind polar. Neither the full survey nor the training subset activated directional support.

* Each fit proposed 225,792 components, refined and retained 2,899, and produced 8,192 positive weights. The two fits share exact posterior and site-array digests. There were no numerical warnings. See [production](fit.json), [archive](archive-fit.json) and [direct differences](between_engines.csv).
* Both reproduced all [55 original forecasts](forecasts.csv). The maximum absolute changes were below $2.1\times10^{-14}$ in log medians, $7.6\times10^{-14}$ in log scores and $6.0\times10^{-15}$ in CDFs. Five archived point-score rows are reported minima. They remain in the software comparison only. This study does not count them as measured beds.
* Neither version required a bisection fallback for the historical medians. The independent inversions of all site and envelope CDFs had residuals below $4\times10^{-16}$. The smallest signed margin at $\pm10^{-7}$ log cm was above $1.44\times10^{-9}$ in [separate scalar calculations](checks.csv), enough to retain both signs after the stated $10^{-9}$ CDF perturbation. These are numerical checks in ordinary floating point.

The two engines reproduce one fitted approximation. This comparison cannot validate screening, the physical noise model, frost disturbance corrections, the volume of the eruption or independent field performance. In particular, the observed discrepancy gives no basis for multiplying an inferred deposit volume by the local thickness ratio.
