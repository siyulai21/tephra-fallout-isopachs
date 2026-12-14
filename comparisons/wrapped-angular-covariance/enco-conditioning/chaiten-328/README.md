# Superseded Chaitén input for a numerical check

[Frozen extension](../chaiten.md) · [Seven primary numerical checks](../README.md) · [Frozen fitting table](chaiten-2008-may-fitting.csv)

**Use this 328-site table only to test numerical implementations.** Its SHA-256 is `f7cd88a8dc1bd2dd7d726f5fad36e6169ef96861d075c1854c97afe36df1c5cd`. The fitted observations include ten upper limits, four intervals and five minima fitted as measurements. This is a superseded development input. Exclude it from reconstructions, catalogue totals, calibration sets and comparisons of the eruption's physical volume.

The input was fixed before the evidence review located F. Alfano's 2011 University of Geneva doctoral thesis, [*Morphology and microtextures of tephra particles*, Tables A3.1–A3.6, pp. 82–87](https://doi.org/10.13097/archive-ouverte/unige:18489). It gives original UTM positions for 69 proximal stations and site-specific layer tables clarifying lower limits, traces and an apparently displaced α row. Preserving the provisional bytes makes the numerical comparison reproducible without implying continued acceptance of those interpretations. This file remains outside the input registry.

**The revised composite also has 328 rows.** The first post-thesis composite, SHA-256 `ac6e93ea0f659bc2581f74319f64a8321573d68b1dd7751a81de01843861d15b`, has seven intervals and 36 minima. See the Chaitén evidence audit at `data/audits/chaiten-2008/README.md` for the station-level revision. Distinguish editions by checksum when replaying the calculations. The computational fixture here has four intervals and five minima. The accelerated packet used for this check had posterior SHA-256 `ba8ef482cdc735fc3e324aadf979cad424198a26af1674bac67a1356d43627a5`.

## Numerical checks

The historical comparison used the [integrated solver](https://github.com/siyulai21/tephra-fallout-isopachs/tree/5570b366e13399526e18171dbd93b0278c415418) with the same single-thread settings as the seven primary surveys. The screen selected 560 shapes across eight covariance groups. The largest group contained 142 shapes. In this group the [ratios of scalar to integrated CPU time](backend-groups.csv) were 1.28, 4.30 and 9.29 for one, eight and 32 shapes. Each median uses three repeats. The singleton uses the scalar fallback. Short-call variation can dominate such a measurement. The largest difference between the integrated and scalar proposal states was below $5.69\times10^{-14}$. None of the stopping iterations changed. The [development comparison](groups.csv) separately tested the prototype.

The [prototype replay](posterior.csv) reproduced all 8,192 draw assignments in the accelerated packet. The largest absolute log-mean discrepancy at the 96 probes was below $1.17\times10^{-12}$, and the largest change in the mixture CDF at the reference quartiles was below $3.34\times10^{-15}$. The [block measurements](blocks.csv) used the original three-quartile solver. Median CPU time for 96 locations including mixture construction ranged from 0.293 seconds near the vent to 0.674 seconds near the antipode.

Because the provisional packet already used grouped conditioning, the most informative check was a [complete comparison against the scalar solver](backend-posteriors.csv) on the same machine. Each solver screened, selected and corrected its own posterior. They agreed on the component identities of all 8,192 draws. The total variation of the normalized weights was below $6.30\times10^{-16}$. The largest component log-mean discrepancy at the 96 probes was below $1.24\times10^{-12}$ and the largest CDF discrepancy below $8.11\times10^{-15}$, including predictions with and without observation noise. The simultaneous integrated and prototype comparison also preserved every draw assignment. These checks apply only to the old fitting edition.

## Reproduce the separate computation

Use the [same environment](../../enco-tail/reproduce.md#restore-the-frozen-evidence) as the main study. The source directory must precede the working checkout on the Python path. The regenerated experimental fit lives only under the separate results directory. This calculation uses no geological archive-probe or map output in its comparison.

~~~sh
engine="$PWD/$work/fit-sources/5570b366"
fixture="$PWD/comparisons/wrapped-angular-covariance/enco-conditioning/chaiten-328"
probe="$out/conditioning-chaiten-328"
mkdir -p "$engine" "$probe"
git archive 5570b366 src data/datasets.json | tar -x -C "$engine"
(
export PYTHONPATH="$engine:$PWD"
python -P -m src.empirical_isopach.cli fit "$fixture/chaiten-2008-may-fitting.csv" \
  --name "Superseded numerical test input" --numerics accelerated \
  --output "$probe/packets/chaiten-2008"
python -P -m benchmarks.wrapped_angular.enco_ep_benchmark --posterior \
  --root "$old" --case chaiten-2008 --incoming "$fixture" \
  --packets "$probe/packets" --output "$probe/development"
python -P -m benchmarks.wrapped_angular.enco_backend \
  --root "$old" --case chaiten-2008 --incoming "$fixture" \
  --packets "$probe/packets" --output "$probe/production"
python -P -m benchmarks.wrapped_angular.enco_collect chaiten-control \
  --source "$probe/development" --source "$probe/production" --output "$probe/tables"
)
python -m pytest -q tests/test_enco_chaiten_control.py
~~~

The comparison checks the posterior, training identifiers and numerical predictions. The map title and external inventory are absent from the likelihood. Regenerating this fixture reconstructs the numerical inputs without reproducing the superseded presentation or site inventory. Check the input and posterior digests before comparing results. A different linear algebra stack can alter low-order digits.
