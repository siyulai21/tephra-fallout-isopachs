# How the Minoan field interpretations affect the map

Each scenario fits the same all-site wrapped angular covariance model to its retained observations. The twelve named probes are evaluated even when their own observations were withheld. Integral columns use the whole Earth and the same fine quadrature. The principal publication independently checks the integrals against its grid. All six fits passed the recorded numerical and integration checks.

| Assumption | Rows | Median map km³ | Q25–Q75 maps km³ | Phira quarry median cm |
|---|---:|---:|---:|---:|
| [Principal field decisions](principal.json) | 168 | 31.31 | 24.34–42.03 | 105 |
| [Omit all accepted Bond and Sparks sections](omit-bond.json) | 122 | 30.95 | 23.72–42.06 | 109 |
| [Omit 21 qualified observations](omit-qualified.json) | 147 | 26.96 | 20.41–37.80 | 108 |
| [Thin six neighbouring sections or cores](thin-neighbours.json) | 162 | 31.50 | 24.46–42.30 | 104 |
| [Weaken the four caps and two field ranges](weaker-transfer.json) | 168 | 31.03 | 24.06–41.78 | 104 |
| [Use six alternative reported readings](alternate-readings.json) | 168 | 31.46 | 24.32–42.55 | 105 |

- The survey omission tests the near-vent spatial information recovered from Figure 1b. The neighbour test drops three nearby map sections together with one Lake Marmara borehole, one Belevi borehole and one member of the MD04 pair. Those omissions probe spatial dependence and uncertain section overlap.
- The qualified-record omission removes the four caps, Acıgöl, the disturbed V10-58 and MD04 recovery, named Cretan and Rhodian interpretations, the KL49 and three GGC marine readings, and several early ship or lowland records whose quantitative attribution relies on later tabulation.
- Weaker transfer doubles all four gross caps as a hypothetical 50% retention scenario. It allows only the 15 cm upper limit at Acıgöl and uses the cave discussion’s 5–9 cm Pelekita range.
- Alternative readings substitute 28 for 26 cm at BS76-05, 1.2 for 12 cm at TR172-27, 4 for 24 cm at MC7, 210 for 40 cm at TR172-3, 212 for 196 cm at V10-50, and 14 for 17 cm at Didim. These are published alternatives to the same observations. Their endpoints are retained as source disagreements.

Across these choices the median map integral spans 26.96–31.50 km³. The conditional 95% volume interval of the principal reconstruction is 25.2–68.3 km³. Geographic held-out point coverage is 78.2% at nominal 95%, with weaker performance in two of four geographic folds. [Field decisions](../../../data/audits/Minoan/occurrence-review/README.md) · [Case and maps](../../../eruptions/minoan/README.md) · [Replay script](../../../benchmarks/wrapped_angular/minoan_occurrences.py)
