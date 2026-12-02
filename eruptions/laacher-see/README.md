# Laacher See airfall

The VEI 6 Laacher See eruption dispersed ash from the East Eifel across central and northern Europe about 13,000 years ago. This case combines primary fallout from the lower, middle and upper eruptive sequence. The audit accepts 136 geolocated thickness observations from a catalogue of 643 localities. [Source audit](../../data/audits/Laacher-See/README.md) · [Reported evidence](../../data/eruptions/Laacher_See.csv) · [Fitting CSV](../../data/eruptions/Laacher_See_fit.csv)

![Laacher See primary fall thickness observations](observations/overview.png)

The 80 measurements, 6 reported minima, 47 ranges and 3 upper limits cover all eight compass sectors. Much of the measured record lies northeast of the vent. The full site ledger preserves reworked beds and distal cryptotephra occurrences, including the geochemically correlated Nahe and Körslättamossen cores. [Numbered maps, close-ups and site index](observations/README.md) · [All 643 locality decisions](../../data/audits/Laacher-See/localities.csv)

## Wrapped angular covariance

The whole-Earth median-thickness map integrates to **19.9 km³** of bulk primary fallout. Integrating its pointwise 25th and 75th thickness percentiles gives **14.1–28.7 km³**. The mapped crater dimensions supply a source-area prior. Glees is the closest accepted site, 2.36 km from the reference vent, and all observations fall outside the model’s source-local partition. The western continuation and near-vent maximum therefore depend on the model. [Native fit and median map](results/wrapped-angular-covariance/README.md) · [Mapped source dimensions](../../data/audits/Laacher-See/wrapped-source.geojson)

![Laacher See proximal, intermediate and full deposit](results/wrapped-angular-covariance/three-scales.png)

Equal-weight geographic holdouts give a negative log score of 1.72 and 91.3% coverage for the 95% preserved-bed interval at point observations. Removing Hämelsee raises the independent median-map integral from 19.86 to 20.77 km³. Testing the two Netzen readings gives 19.79 and 19.87 km³. The southern and southwestern thin tails and the thick near-source core have different levels of field support. [Field sensitivity results](../../comparisons/wrapped-angular-covariance/european-airfall/laacher-see-sensitivity.json) · [Contour support](results/wrapped-angular-covariance/support.json.gz) · [Thickness–area fits](results/wrapped-angular-covariance/volume-methods/volume-methods.csv)
