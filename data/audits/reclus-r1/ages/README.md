# R1 radiocarbon limits

**The critical contacts disagree about a single late-glacial age.** A bed emplaced 14,900 cal yr BP would require the dated peat or soil at Río Tres Brazos and Chorrillo Rosario to be unusually old relative to their measurements. Shifting the event to 14,100 cal BP helps at Río Tres Brazos but makes the overlying material at Vega Benítez, Lago Dorotea and Pantano Dumestre unusually young. Estancia Otway spans every tested age. The evidence does not justify averaging dates on opposite sides of the beds.

[Plan](../../../sources/reclus-r1/AGE-CHECK.md) · [Source files, methods and replay](../../../sources/reclus-r1/AGES.md) · [Contact identities](CONTACTS.md) · [Checksums](SHA256SUMS)

![Single-contact ordering fractions at seven fixed calendar ages. Low support at Río Tres Brazos for 14,760–14,940 BP, low support at Vega Benítez for 14,100–14,300 BP.](ordering.svg)

## How to read the comparison

A date measures sampled carbon. Its relation to a bed depends on emplacement, preservation, material and stratigraphic assignment. In turn, the age of a bed constrains the eruption only if the assigned event and deposition time are correct. We test one sample at a time. The fractions in this study cannot be multiplied or interpreted as probabilities for an eruption, a correlation or contamination.

Use calendar years before AD 1950 with larger values older. The reference at each site is a uniform calendar age from 0 through 50,000 BP. For a measured radiocarbon age R with analytical error s and a calibration curve with linearly interpolated mean A(t) and uncertainty u(t), the age density is proportional to

$$
\frac{\exp\left[-(R-A(t))^2/(2(s^2+u(t)^2))\right]}{\sqrt{s^2+u(t)^2}}.
$$

This is a separate Gaussian measurement model at each curve year. It assumes independent measurement and pointwise curve uncertainty. No paired curve ensemble or regional reservoir offset is assumed. For underlying material, the event must be *younger*, so the allowed fraction at E is the area at t ≥ E. For overlying material, the event must be *older*, so take t ≤ E. A within-bed bone receives no directional score. [Ordering fractions](directions.csv) are rounded to nine decimal places. Displayed zeroes and ones can reflect rounding.

Use SHCal20 as the main southern terrestrial curve. [All results](ages.csv) also include IntCal13 as used by Del Carlo et al., SHCal13 and IntCal20. Seven candidate ages stress the younger Potrok Aike interpretation (14,100–14,500), a 14,760 ± 180 estimate cited by Smith et al., and the approximately 14,900 estimate in Stern et al. These do not represent a common uncertainty model or independent dating studies. The [two-sided contact screen](brackets.csv) shows ages at which **each** side independently permits at least 2.5% support, from the upper material’s 2.5th percentile to the lower material’s 97.5th. It is a descriptive filter with no joint confidence interpretation.

## Findings

* **Río Tres Brazos.** The calibrated substrate RC491 has median 14,118 and central 95% range 13,905–14,716 cal BP. A small second concentration of density around 14,760 means that 14,760 lies inside one of the three highest-density ranges. Yet only 1.16% of the density lies on its older side. The ordering fractions at 14,100, 14,300, 14,500 and 14,900 are 60.3%, 5.68%, 2.73% and 0.00040%. At 14,500 the fraction varies from 0.30% under SHCal13 to 5.73% under IntCal20. Curve choice matters near the 2.5% screen. The older dates are difficult under every tested curve.
* **Chorrillo Rosario.** The signed primary reading of QL-4294, 12,060 ± 80 conventional yr BP, places only 1.02% of the SHCal20 reference density older than 14,100. At 14,900 this drops to about 3 × 10⁻⁸ of the total density. The Spanish abstract variant 12,600 ± 80 makes the corresponding fractions 99.998% and 48.9%. Keep the main and alternative interpretations visibly separate. The older underlying reading from the Spanish abstract lacks the direct laboratory linkage retained in the paper’s figure, text and the later source.
* **Vega Benítez.** The upper constraint omitted from Stern et al. Table 3 has a decisive effect. At 14,300 its ordering fraction is 1.43%, while at 14,900 it reaches 93.1%. Taking 25 or 35 yr as the uncertainty for the underlying date has much less influence. Both versions allow roughly half the density on the required side at 14,900. Lago Arauco gives a weaker 11.6% on the same side at that event age, and its limiting sign depends on the table.
* **Legacy labels.** The supplementary 1992 comparison asks whether two labels from La Discordia could both represent this R1 using their printed limits. The 90-02 pair can accommodate some older candidates, with an SHCal20 overlap from 14,480 to 15,980 cal BP in this screen. The young 90-1 control fails the ordering by a wide margin. [Read the label conflict](../del-carlo/README.md) before treating the younger horizon as R1.

## Numerical and source checks

[Resolution comparisons](resolution.csv) repeat the normalized annual trapezoid integration at quarter-year spacing. Quantiles use linear interpolation of the cumulative values, and the older tail is summed from the opposite end to avoid losing tiny residuals to subtraction. The largest absolute ordering change is 0.0000121 and the largest quantile change is below 0.2 yr. An [independent segment integral](diagnostic.json) evaluates the Río Tres Brazos case with Gauss–Legendre quadrature separately in each native interval split at candidate ages. At 12 and 24 nodes the two rules agree within 10⁻¹¹ in ordering and relative normalization. The largest annual ordering discrepancy against that integral is under 0.0000059. Calibration, context and source interpretation dominate this numerical uncertainty.

Highest-density ranges use 95.4% mass and yearly grid points with half endpoint weights. Include all density ties at the threshold and retain separated spans. [IntCal13 comparisons](reported.csv) reproduce the eleven D18 numerical medians within 1.5 yr, systematically slightly younger. Ten dates match both outer range endpoints within one year. RTB-1C has a reported younger endpoint of 277, but there are also modes at 0–8 and 151–172 in this calculation. This is an outer-envelope discrepancy, not evidence for a new local event. RR-2A is reported modern. Its formal pre-1950 calibration and the other young ages are especially sensitive to truncation. For example, SHCal20 places 74% of the conditional RR-2A density in the first 100 yr. No post-bomb calibration is attempted. No determination here reaches the upper limit of 50,000 within the displayed precision.

The prior Stern calculation used 18 selected determinations at mean 12,685 ± 260. Adding the five Table 3 limiting numbers as if they were independent measurements of the same age yields 12,673.26, close to the new quoted 12,670 ± 240. Treating the old spread as a sample standard deviation would give 245.12. This is an arithmetic check under unverified assumptions. The new dates include opposite stratigraphic signs, several dates constrain deposits rather than events, and the reported summary does not provide a defensible likelihood for a synchronous eruption.

## Offset sensitivity

The [shift tests](shifts.csv) alter the laboratory mean alone. Under SHCal20, shifting RTB-2A by +250 conventional years raises the permitted fraction at 14,900 from 0.000004 to 0.087. At Chorrillo Rosario the corresponding shift raises QL-4294 from about 3 × 10⁻⁸ to 0.0036. Some shifted values for young controls lie outside meaningful pre-1950 calibration and have no chronological interpretation.

The [mixture diagnostic](mixtures.csv) compares each measured mean R to atmospheric fraction modern F at the candidate age. If a hypothetical carbon pool began at F and mixed with fraction f of carbon at fraction modern 1, then f = (exp(−R/8033) − F)/(1 − F). At 14,900 the RTB-2A and QL-4294 readings would correspond to 1.03% and 1.66% of that modern end member. These figures assume initial material exactly contemporaneous with the candidate. Underlying material may predate the event, and the end member, measured fractions and mixing process are unknown. The arithmetic demonstrates sensitivity. It supplies no evidence of contamination or physical correction.
