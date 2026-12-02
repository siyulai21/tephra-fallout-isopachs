# Alternative continuations tested

The starting point is the thirteen-case wrapped release at `f4168ee6271659e5e0d8ee8651addf54fbabfe0a`. The trials reused each eruption’s accepted sections, bounds and buffered geographic folds. The exploratory Toba calculations used that release’s 2 cm Lake Malawi upper bound. The final comparison also fits the subsequently audited 0.1 cm bound. [Previous publication](https://github.com/siyulai21/tephra-fallout-isopachs/tree/f4168ee6271659e5e0d8ee8651addf54fbabfe0a)

| Change to the regional field | Field or predictive result |
|---|---|
| Continue the isotropic radial correction from the first observed radius and restore sections inside a hull of possible flank vents to the regional fit | This removed the paired 128 cm excursions at Bunmei and the northeast kink at An-ei. An-ei’s western 4 cm crossing moved only from about 17.3 to 16.2 km. |
| Apply geometric dilution across and against the candidate wind, with a second branch representing the original geometric kernel | An-ei’s western 4 cm crossing shortened to about 11.1 km. Its eastern 4 cm reach also shortened from about 42 to 32 km. B-Tm’s geographic negative log score increased from 1.407 to 1.454. |
| Vary the dilution continuously with interpolation variance at each map bearing | The western extent contracted. The southern side of the An-ei field acquired repeated small troughs at successive levels. They followed the layout of sampling rays. [Rejected map](anei-station-bearing.png) |
| Confine extra geometric dilution to opposing winds and allow it to persist into the far field | A two-branch mixture gave Campanian Ignimbrite a geographic score of 4.311, compared with 3.754 originally. Its eastern geographic deletion accounted for most of the loss. |
| Make opposing-wind dilution diminish beyond the fitted source scale | Bunmei and An-ei improved in geographic prediction. The B-Tm intermediate field developed a conspicuous western pinch. [Rejected three-scale comparison](b-tm-unrestricted.png) |
| Displace the geometric dilution centre downwind by $es$ with vertical scale $s$ | Re-estimating the transport mixture enlarged An-ei’s western 4 cm radius to about 23.5 km. |
| Weight the finite-source correction by angular support at the opposing transport bearing | Each candidate wind gets one weight for the entire deposit. This preserved B-Tm’s intermediate western arc while reducing the unsupported western reach at An-ei. [Final paired evaluation](../README.md) |

On the final three target cases, the two source changes by themselves give geographic negative log scores of 0.971 at Pinatubo, 1.500 at Bunmei and 1.791 at An-ei. Adding the upwind term gives 0.969, 1.504 and 1.798. The western extrapolation at An-ei is the geological reason to distinguish the alternatives. [Training-only ablation scores by block](ablation-folds.csv)

The screening fits retained the original prior-only source process for unsampled calderas and used the first exterior radius for the inner continuation. The final fit uses the first radius of any training observation and conditions its reference surface on regional fallout wherever a separate source excess is unidentified. The final maps and scores come from that complete implementation.
