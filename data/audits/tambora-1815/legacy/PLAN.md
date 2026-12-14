# Tambora 1815 • sensitivity of the supplied points

## Scope fixed before these refits

The published repository map uses 26 points with a pointwise-median integral of about 119 km³. Its two explicitly marked pseudo-observations are already excluded. [Kandlbauer and Sparks (2014), Table 1, p. 95](https://doi.org/10.1016/j.jvolgeores.2014.08.020) explains the sequence of the 26 numbers, including its nominal conversions. Some positions and thicknesses disagree. Some of the *matching* numbers are interpretations of verbal accounts. This retrospective experiment asks which decisions affect the reconstruction. It does not select historical evidence by agreement with a published volume.

Freeze longitude 118° E, latitude 8.25° S. Use the complete supplied CSV, SHA-256 `76a07a260bdc4b6430b5c0034075a3be91f7c7f762f6d1f46d985fc9ae7883cf`. Assign names in the order of Table 1 rows with a numeric cm entry, including its zero for Ternate. Check unchanged matches and every difference. Record the two other CSV rows and verify they are ignored in every fit. Use the locations and thicknesses in the supplied CSV except for the named changes below. Do not silently convert reported minima, upper limits or ranges in this point-only comparison. Source-complete alternatives belong to a subsequent stage.

## Factorial comparison

Cross all four switches. Zero switches reproduces the legacy data.

| Switch | When enabled |
|---|---|
| Coordinates | Change the latitude of Snellius 167 from −7.20 to −7.82 and longitude of T84-27 from 118.8 to 117.8 as printed in Table 1. |
| Ternate | Omit the supplied 0.01 cm point. The table's zero represents a report of no perceived dust, without a quantitative detection limit. |
| Distal proxies | Omit the assigned 0.1 cm at Bengkulu, Brunei and Banda Island together. |
| Historical proxies | Omit the placement of 4 ft at an unspecified foot of the mountain and the 0.25 cm assigned to a knife-back depth at Batavia (Jakarta). |

Also change **each coordinate alone** under both the original and the fully reduced set of points. This gives 20 separate surveys. For the 16 factorial combinations decompose the change in log integrated median map volume from all switches off to all on, by averaging each switch's contribution over the 24 possible orders. Report the range of individual increments too. Treat non-additivity as part of the result. Report the two separate coordinate effects and their interaction at the two endpoints.

## Marine sensitivity

Start at the endpoint with all four switches on. The 1938 station list and 1943 sediment study predate the compilation. For the four *included* Snellius stations (167, 172, 173, 180), substitute each of the following position sets together. Use ship positions at the wire sounding under linear interpolation, station starts, then station ends. Retain times through midnight. These are positional scenarios only. They do not identify a core location exactly. With interpolated positions, also omit station 180, a possible deep-basin accumulation. Separately omit all four stations. Keep the 1980s and later core compilation rows in these checks, including the Table 1 position of T84-27. Do not introduce the three additional 3 cm results or turn sample lengths or ash percentages into beds in this comparison.

## Quantities to report

Use the current full-data wrapped likelihood at [846cd528](https://github.com/siyulai21/tephra-fallout-isopachs/commit/846cd52850efef0682c2f65347b9fd6defeabdb2) with the accelerated numerical implementation. Check the 225,792 proposed components, the effective crosswind-polar continuation with no near-vent directional support, retained weights, diagnostic status and the signed baseline integral. Use identical fitting settings, recomputing survey-dependent terms from each survey.

Integrate the pointwise median over the complete equal-area Earth with the two production quadrature rules. Record totals, contribution beyond the last observation, vent median and local scale probabilities. Keep the actual threshold for the last observation in each row. Repeat changes above 1% between integration rules with a 32 × 288 rule shifted by 0.875 angular cells. Flag remaining changes above 1% and withhold any ranking they could reverse. Record every failure. A median surface integral can change without a corresponding shift in the entire distribution of coherent volumes. Neither a sampling interval nor a revised official volume follows from the factorial decomposition.

The numerical switches deliberately overlap several known defects. Holding some choices fixed in a contrast is a diagnostic device and does not validate any of them. Interpret marine equivalents, uncertain historical units, eruption phases, additional sites and modern core positions against their own source evidence before revising the data edition.
