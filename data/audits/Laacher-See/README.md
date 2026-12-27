# Laacher See primary airfall

The ca. 13 ka VEI 6 eruption in the East Eifel produced lower, middle and upper Laacher See Tephra. This edition follows the total local airborne sequence. It includes 136 observations at 136 locations, spanning 2.36 km from the reference vent at Glees to 736 km at Vallensgård Mose on Bornholm. The reference is 50.41666667° N, 7.266666667° E. [Eruption catalogue, event 156](https://vogripa.org/searchVOGRIPA.cfc?id=156&method=detail) · [Interactive atlas](https://siyulai21.github.io/tephra-fallout-isopachs/#laacher-see)

## Which records constrain thickness

| Original evidence | Count | Treatment |
|---|---:|---|
| Thickness measurement | 80 | Reported centimetres |
| Minimum only | 6 | Fit at the reported minimum |
| Two-sided range | 47 | Likelihood over both endpoints |
| Upper limit | 3 | Upper-censored at the reported limit |

All 643 workbook locality rows retain their row number, source class, reported text, citations, decision and accepted observation ID where applicable. The compiler assigns 339 records to primary, 174 to reworked, 90 to mixed primary and reworked or secondary, 6 to secondary, and 34 to uncertain or unspecified classes. A quantitative entry in column G and a primary-fall classification establish the normal inclusion rule. Column H is a derived mean and column L is burial depth. Entries without an original log remain attributed to the compiler. [Full locality crosswalk](localities.csv) · [Data release and original workbook](../../sources/laacher-see/README.md) · [Input hashes and counts](provenance.json)

- At Hämelsee, Jones et al. identified a visible, approximately 500 µm bed in their later core. The accepted 0.05 cm supersedes the earlier workbook’s 0.0002 cm for older profiles. At Luttersee, Chen’s LUTTERS2 register places the ash between 845 and 870 cm and gives a more precise core position. Its 25 cm enters once. A second workbook entry links back to the same core and supplies a multi-source range. [Hämelsee study](https://doi.org/10.1111/bor.12250) · [Luttersee core register](https://doi.org/10.1594/PANGAEA.56808)
- Hohe Wurzel preserves 40 cm of identified primary fall, Rotes Moor profile II preserves 5 cm below a hiatus and Bad Breisig preserves more than 60 cm. Their mixed or fluvial material is separately identified. At Geilen and Kruft the dated eruptive sequence continues beyond the named proximal subunits, so the measured subunits supply minima. Mendig and Krufter Ofen have large mixed thicknesses without a separated local airfall reading. [Field decisions by original row](../../sources/laacher-see/field-review.csv)
- Netzen has an unresolved disagreement between the stated cap and three lithological contacts. Seven Göttingen-area shelters share one catalogue coordinate even though the excavations are distinct. Slash-separated Hahn and Opp values and the multi-pit Gaterslebener See record lack an attributable local total. Repeated 10–20 cm ranges west of the vent share Jungerius et al. as a source and are retained with their common origin. [Locality crosswalk](localities.csv) · [Tephrabase shelter register](https://www.tephrabase.org/cgi-bin/tbase_euro1.pl?country=12&tephra=83)
- The Nahe coring study recovers a location and a cryptotephra occurrence for the otherwise empty workbook row 577. Körslättamossen, Gasserplatz and Lake Medvedevskoye illustrate different limitations on bulk thickness. Shard counts, sample thickness, reworked grains and unsurveyed directions supply no calibrated local detection limit. The inventory contains 506 geolocated records outside the fit and preserves doubtful attributions. [Archive inventory](archive-probes.json) · [Nahe](https://doi.org/10.1002/jqs.3264) · [Körslättamossen](https://doi.org/10.1002/jqs.3033)

Replay the crosswalk, archive inventory, reported and effective CSVs with `python -m benchmarks.european_airfall --verify`. The study uses individual tabulated values and logged beds throughout. [Reported values](../../eruptions/Laacher_See.csv) · [Registered fitting CSV](../../eruptions/Laacher_See_fit.csv) · [Case home](../../../eruptions/laacher-see/README.md)
