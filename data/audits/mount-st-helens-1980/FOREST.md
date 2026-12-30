# How much May 18 ash could the forest floor contain?

The [soil ledger](forest-pedons.csv) records 67 USDA Natural Resources Conservation Service Official Series Descriptions. At **12 forest sites**, the field scientist identified 1980 Mount St. Helens ash in partially decomposed organic material (Oe) under a separate layer of fresher litter (Oi). A mineral A horizon starts at the logged Oe base. We interpret these sections as **conditional upper limits of 2.54–10 cm** on the local bulk May 18 fall. No pit supplies a direct measure of that fall or identifies A3 separately.

## What gives a limit

Each edition's *Typical Pedon* supplies one dated observation with an individual slope and two depths. Each *Type Location* supplies the coordinate. The litter cap, separation of organic horizons, specific attribution of ash to the buried layer and absence of an identified break at that horizon support local retention. The field descriptions give no assayed proportion of ash. The mineral horizons can also include older volcanic material. We exclude them from the calculation.

Let W be the vertical width of the mixed layer in cm, f the fraction of its bulk depth occupied by May 18 material and r the surviving bulk depth of this material divided by the original local fall T. Then rT = fW. For a conditional ceiling assume **r ≥ 0.5**, yielding T ≤ 2W since f ≤ 1. The same ceiling holds if r ≥ f/2. A smaller share of the layer can compensate for some additional loss. This does not require assigning the full 1980 deposit to a single day.

* [Sarna-Wojcicki et al., USGS PP 1250, p. 581, right column](../../sources/mount-st-helens-1980/reinspection/pp1250-p581.png) estimated that initial thickness averaged twice the post-rain reading on the Ritzville traverse, using mass per area and neighbouring dry stations. This is a regional scale for the assumption. It is an average over another traverse and supplies no guaranteed minimum retention at any pit.
* [Cutler et al. (2018)](https://doi.org/10.1007/s00445-018-1251-z), [manuscript](https://www.pure.ed.ac.uk/ws/files/75512092/75511960._Dugmore.pdf), lines 253–264, 420–438 and 467–511, compared forest sections with the original transects and found strong preservation beneath conifers and in undisturbed steppe around Ritzville. Forest depths often exceeded the early estimates. Trapping, delayed delivery, organic matter and later ash can all add volume. Those sites support testing retention here but do not calibrate these individual slopes.
* The [May and July tracks](../../sources/mount-st-helens-1980/reinspection/pp1250-p595.jpeg) and [Idaho stand observations](bilderback.md) support May 18 exposure in this sector. Near Spokane the July plume complicates identification. Treat the entire host as available to May 18 even if part belongs to later falls. A date error, downward migration beyond Oe, substantial slope loss, or greater compaction can invalidate the transfer. In that case keep the soil occurrence alone. No contour contributes a number.

## Reproducing the decisions

Subtract Top from Base, multiplying inches by 2.54. Use the individual contacts even where the series gives a wider range. Blackprince, described 16 June 1982, has 0–0.5 in litter, 0.5–1 in mixed material and A from 1 in. Thus W = 1.27 cm and the ceiling is 2.54 cm. At Taney use the 2002 redescription, not the initial 1965 survey. The 3–5 cm mixed interval gives W = 2 cm and a 4 cm ceiling. Host widths remain in the ledger. The [reported table](../../inputs/mount-st-helens-1980-freezer-reported.csv), fitting table and [register](../../inputs/mount-st-helens-1980-phases.csv) carry only one upper limit per pit. Complete denotes coverage assumed for this ceiling on the whole local event. It does not certify preservation of every particle.

The ten Idaho profiles and two in Spokane County, Washington, have slopes of 4–42%. As a conservative screen set aside the three buried profiles above 50% grade (McCrosket, Bouldercreek and Saint Maries, 54–70%) because downslope export is particularly uncertain. This separates the steepest group without asserting a physical threshold. Check loss on moderate slopes too by omitting all above 20%.

The ledger compares the original WGS84 or NAD83 fixes (negligible datum difference here, DMS converted arithmetically) to the prior register and separately to SW and JD point readings using WGS84 geodesics. Decimal digits preserve the conversion. Sharptop is 330 m from UA 3165, a separate 2018 soil sample with a 3 cm minimum. Its value already exceeds Sharptop's 2.54 cm host width. Hobnail's 1.27 cm host also falls below SW379's 1.55 cm reading 10.37 km away. Local heterogeneity and compaction matter. Blackprince has no SW or JD point closer than 63 km. No pair is summed or treated as colocated.

## Search and negative evidence

On 30 December 2026 UTC screen the [OSDRegistry snapshot](https://github.com/ncss-tech/OSDRegistry/tree/b13c37ebe8de7fe4a455e0fa60f6d0b08686972b/OSD) (24,928 text descriptions, ZIP SHA-256 d10cd287bd76121c2ef70f3f88f82f3c7db11c58ad629d5c4d7d903957650e3b) for 1980 with St Helens spelling variants and other named tephras. Also search for ash or tephra within 57 characters of 1980 in either order, including “1980 volcanic”. Reopen the official entries at the individual URLs in the ledger. SHA-256 refers to the HTML bytes. Inactive HOBO returned 404. Its archived 22 September 1986 profile and DELETE_MEI duplicate Hobnail by date, slope, coordinates and contacts. Count Hobnail once.

* Of 42 live logs mentioning 1980 within the typical pedon, exclude the duplicate, three steep sites and the 26 logs without a matching buried horizon. These include cultivated Tensed, discontinuous Lakestarr and [Stutler, Kaat and Wasku](preserved-beds.md). An exposed mixed horizon, even with an abrupt lower boundary, offers weaker evidence for retention. No generic limit follows from “small amount”. The Pileup and Fifesridge longitude offsets from the section corner also disagree in direction despite similar coordinates.
* The other 25 records lack a site-specific 1980 horizon in the example pedon. “Some pedons” at Quinnamose (0.25–0.75 in) and Swakane (6–18 mm) are regional leads only. Lahar or avalanche parent materials provide no fallout depth.

Compare omission of all 12, the steeper group, both Washington sites and Sharptop alone. Test W and 4W in place of 2W, spanning full retention through a quarter under a pure-ash end member. Use the same folds for paired errors at unchanged sections. Review outer reach and supported phase layers without selecting the assumptions by fit.

## Effect on the reconstruction

Single predicts 0.098–1.334 cm at the 12 sites, below all conditional limits. Sharptop gives 1.203 cm despite a nearby 3 cm minimum at UA3165. Retaining all 12 changes Single from 1.16682 to 1.1670 km³, with the tail falling from 0.068 to 0.062. Joint changes from 1.00817 to 1.0077 km³. Only about 0.1895 km³ is assigned to A3. The eastern 0.5 cm reach changes from 547 to 545 km in Single and remains near 496 km in Joint.

| Alternative | Single km³ | Joint km³ |
|---|---:|---:|
| Omit all 12 | 1.16682 | 1.00817 |
| Omit slopes above 20% | 1.16731 | 1.00807 |
| Omit both Washington sites | 1.16703 | 1.00765 |
| Omit Sharptop | 1.16705 | 1.00767 |
| Use W | 1.16510 | 1.00399 |
| Use 4W | 1.16681 | 1.00815 |

The drop in Single's block error for ceilings from 3.362 to 0.274 largely reflects the increase from one to 13 sites. With the revised folds applied to both editions the sole common ceiling, MSH-BC87-NE, scores 3.559 both times. Mean absolute log error on the same measurements changes from 1.282 to 1.275 by block (185) and stays at 1.806 distally (55). Only 141 measured sections have paired Joint block predictions. Their mean changes from 1.429 to 1.428. The loose ceilings give little leverage on volume and cannot establish how much ash each forest retained.

[Case, scores and map](../../../eruptions/mount-st-helens-1980/README.md)
