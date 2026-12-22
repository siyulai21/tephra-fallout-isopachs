# Can two trace readings explain the Mount St Helens prediction errors?

**The revised model underestimates thickness at 51 of 51 shared stations in one test and 50 of 51 in the other.** Changing either exceptional held depth to any positive value leaves the increase in mean absolute log error intact. The conclusion about predictive density is more fragile. In geographic fold 3 the apparent improvement disappears when we score only stations also tested in the distal holdout.

This retrospective check uses the [fixed forecasts](FIXED-MASK.md) for airborne fallout on 18 May 1980. Each comparison adds 20 minima fitted at face value and six intervals to 128 training measurements. Both versions forecast the same 52 held measurements. We score the preserved bed. The change in a loss is revised minus legacy, so a positive number means worse predictions.

## What changes with the target list?

| Scored stations | Count per test | Geographic 3, absolute log error | Distal, absolute log error | Geographic 3, negative log score | Distal, negative log score |
|---|---:|---:|---:|---:|---:|
| Each complete test | 52 | +1.8091 | +1.6653 | −0.057130 | −0.506727 |
| Shared stations | 51 | +1.8411 | +1.6995 | +0.000203 | −0.324100 |
| Shared except SW328 and SW344 | 49 | +1.8957 | +1.7480 | −0.006818 | −0.336342 |
| Shared except the two Spokane candidates | 49 | +1.8634 | +1.7181 | −0.071919 | −0.403662 |
| Shared except all TB rows | 18 | +0.8888 | +0.6764 | +0.308446 | −0.179695 |
| Wood only, except SW328 and SW344 | 13 | +0.7989 | +0.5472 | −0.043349 | −0.610254 |

For observed thickness $t$ and predicted bed median $p$ in cm we average $|\ln(p/t)|$. On the shared stations the mean **signed** log ratio fell from −1.504 to −3.598 geographically and −1.430 to −3.534 distally. The revised median underpredicts all 51 sites geographically and 50 distally. The nominal 95% predictive intervals cover 23 → 22 and 20 → 18 observations.

The second loss averages the negative log density at the observed log depth. At JD1 alone the loss falls by 2.9811, enough to explain the geographic improvement across 52. The remaining difference of +0.000203 is numerically positive but practically negligible. JD21 contributes a reduction of 9.8207 distally. That test still improves without it. In an exploratory check, **9 of 52** possible single omissions reversed the geographic score ranking, as did **29 of 51** on the shared set. Single omissions preserved both distal rankings and both geographic absolute-error rankings on the full and shared lists. These counts measure sensitivity to inclusion. They have no sampling-probability interpretation.

## A station plays two roles

The [station file](../../../data/sources/mount-st-helens-1980/MSH80_location-thickness.txt) gives JD1 as 0.03 mm on line 103 and JD21 as 0.01 mm on line 122. The [Davis audit](../../../data/audits/mount-st-helens-1980/reinspection/davis/README.md) supports ash recovery but leaves depth precision unresolved. Geographic fold 3 tests JD1 and trains on JD21. Distal tests JD21 and trains on JD1. The two training sets share 127 measurements and all 26 additions. Selecting the same 51 targets still leaves different forecasts.

For the exceptional target alone, let $a,b$ be the two medians. As its depth varies over positive values, the absolute-error change ranges from $-|\ln(b/a)|$ to $+|\ln(b/a)|$, attained at $b$ and $a$. Add the other 51 changes and divide by 52. The attainable means are **1.80240–1.80905** geographically and **1.66534–1.66831** distally. A true zero has no log depth. The bound leaves the other test's training untouched. At fixed predictions the signed log ratio change, $\ln(b/a)$, is independent of depth. The [separate training experiment](../partial-exposure/exchange/README.md) shows how changing JD21 in training can reverse a comparison of reporting laws.

## Check the field groups

All 53 distinct [targets](helens-fixed/pairs.csv) match one [locality](../../../data/audits/mount-st-helens-1980/reinspection/localities.csv) and one [loading record](../../../data/audits/mount-st-helens-1980/reinspection/loading/sites.csv) by ID, source line and thickness after conversion to cm. The other 241 locality rows and 182 loading rows remain outside this comparison. [Durant et al. (2009), §3.1 and Table 5](https://doi.org/10.1029/2008JB005756) give campaign windows. Exact dates and correction status remain unresolved for individual trace readings.

- **Two shared JD codes.** The [earlier compiler](https://github.com/siyulai21/tephra-fallout-isopachs/blob/a80a525e8fcfc8c8d650dc24cee9329d516aa64a/benchmarks/helens_airfall.py) assigned Davis and 21–22 May by prefix. [USGS Fig. 336](../../../data/sources/mount-st-helens-1980/reinspection/pp1250-p583.png) credits Davis with the Ritzville traverse and four western stations, and Paul Weis with Spokane observations. JD_UNKNOWN3 and JD_UNKNOWN4 (lines 128–129) are 9.68 and 11.07 km from the [Spokane timing reference](../../../data/audits/mount-st-helens-1980/reinspection/TIMING.md#clocked-observations) and 60.06 and 56.77 km from the nearest numbered Davis site, JD17, by UTM 11N grid distance. [Weis's timing report](../../../data/sources/mount-st-helens-1980/reinspection/pp1250-p587.png) contains no station key. The archived [1980 map](../../../data/sources/mount-st-helens-1980/USGS-OFR-80-1078.pdf) (Fig. 1) lacks station keys. Keep both collectors possible and avoid assigning Davis's [rain adjustment](../../../data/sources/mount-st-helens-1980/reinspection/pp1250-p581.png) by prefix. Seek Weis's original communication and field sheets.
- **15 Wood sites and one unassigned report.** The 21 May [Wood traverse](../../../data/audits/mount-st-helens-1980/reinspection/wood/README.md) has a disputed pair near Moscow. WH_UNKNOWN near Libby has no confirmed collector or date. The increased mean absolute log error persists on the 13 remaining Wood stations alone. The [June agricultural fields](../../../data/audits/mount-st-helens-1980/reinspection/VOLUME-CHECK.md#a-separate-field-campaign-near-ritzville) have different preservation and possible overlap with JD10 and JD9. They supply no extra held observations.
- **33 TB codes.** The [Missoula calibration](../../../data/audits/mount-st-helens-1980/reinspection/loading/README.md) creates a shared dependence on the 19–21 May traverse. TB1 agrees with the local reference. TBUNKNOWN near Butte has uncertain membership. Omitting all TB rows more than halves the increase in median error in both tests. Dependence and distance change together.

As an exploratory stress test, multiply all 31 depths from TB4 through TB34 by one positive factor in the 51-station comparison. The [exact product calculation](https://github.com/siyulai21/tephra-fallout-isopachs/blob/v0-legacy-docs-archive/docs/methods/target-robustness.md) finds a single tie at about **0.02486** geographically and **0.02316** distally. Only smaller factors favour the revised medians. Including TB1 moves the ties to 0.02534 and 0.02365. Including TBUNKNOWN in either group leaves those values unchanged to the precision shown. The field evidence gives no basis for such a large reduction. These thresholds describe sensitivity conditional on fixed forecasts and a common conversion.

## Interpretation and replay

The large errors persist without the Montana stations and on the 13 less disputed Wood records. Neither subset is an independent validation survey. They share training data and nearby sites. The geographic density improvement warrants little weight given its dependence on the target list. Retain the stronger near-vent evidence and investigate the spatial model’s ability to reproduce thick distant beds. A dated station key would change the field grouping. Rescoring cannot tell us what a refit on corrected readings would do.

The review started from `a80a525e8fcfc8c8d650dc24cee9329d516aa64a` on 16 December 2026. The overlap and earlier training results were known. Before reading individual forecasts we chose the full and shared sets, paired Wood omission, arbitrary positive trace replacements, signed and absolute errors, density score and coverage. We flagged sign changes or shifts exceeding half the original gap, with differences within 10⁻¹⁰ unresolved numerically. Source subsets, all single omissions and calibration tests followed inspection. The [checks](../../../tests/test_helens_targets.py) read four fitted records, compare exact ratios with log differences and check field identities. The field review took about seven specialist minutes. Four archived forecasts answered the question without a refit. A separate calculation on the raw medians at each change of slope agreed with the reported scale thresholds to better than 1e-12. Independent rechecking of Fig. 336 confirmed the competing attribution. The dates 21–22 May refer to the Davis transect. Neither the source codes nor proximity to the city resolve the two station histories. The [corrected compiler](../../../benchmarks/helens_airfall.py) qualifies the two Spokane profiles and the Butte conversion in both ledgers. The earlier readings, coordinates, training inputs and maps are unchanged.

~~~sh
python -m pytest -q tests/test_helens_targets.py tests/test_idw_control.py
python -m benchmarks.verify_sources --case mount-st-helens-1980
~~~
