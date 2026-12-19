# Somma–Vesuvius, December 1631

The principal input represents preserved primary fallout, including late ash. Of [575 reviewed records](localities.csv), 73 supply thickness at distinct coordinates. The two primary columns are disjoint. A missing layer supplies no zero. Fit an incomplete section at the preserved minimum and score it as a one-sided event. [Reported CSV](../../inputs/vesuvius-1631-airfall-reported.csv) · [Fitting CSV](../../inputs/vesuvius-1631-airfall-fitting.csv) · [Hashes](provenance.json)

- Di Vito et al. (2024), [Zenodo 10814860](https://doi.org/10.5281/zenodo.10814860), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Original field database and credits](../../sources/vesuvius-pollena-472/README.md). Columns I and J give 67 main-sequence and 24 ash readings across 71 sites. At 20 the sum is available. We inferred metres from the paper, converted to cm and transformed WGS 84 UTM 33N positions to longitude and latitude. Ignore lahar columns K and L. Erosion column M applies only to 472.
- [Niihori et al. (2007), p. 131, §4.5 and Appendix 4-6](https://www.eri.u-tokyo.ac.jp/BERI/pdf/IHO82201.pdf#page=13). One approximate 40 cm total at the villa, incorporating about 5 cm of basal beds.
- [d’Oliveira et al. (2026), Table B.2 and Appendix D.1.1](https://doi.org/10.1016/j.quascirev.2026.109873). A 1 cm bed at [MONTI23-II](https://doi.org/10.1594/PANGAEA.989981) is tentatively correlated to 1631. Test omission.

Rebuild both Vesuvius inputs with `python -m benchmarks.mediterranean_airfall`. Use `--verify` to check the saved tables without rewriting them.
