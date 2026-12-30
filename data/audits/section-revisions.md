# Wall and field evidence under section fitting

## Decisions before fitting

Compare the published section model at `e87287a3` with the same model on the revised evidence. Use the revised geographic blocks and distal splits for both editions. Apply each held-out section ID to both training sets and score predictions on shared unchanged sections. The prior Che84 entry shares a proxy with Che-5. Withhold both when testing Che-5. Exclude changes of constraint and identity from paired scores. Report absolute log error on measured thicknesses and absolute log distance beyond admissible intervals separately. Lower errors favour prediction. Report failures and the operational scores with all eligible observations. Use the field evidence for inclusion, irrespective of error direction. No tuning.

Inspect Single and supported Joint at all three scales. Check volumes, extrapolated tail and maximum outward reaches at 1, 2, 8 and 16 cm where resolved. Keep the model and vents fixed. Repeat full-data fits under the following assumptions.

* [Kōkotsuka](kokotsuka.md). Omit the cluster, retain only C7 for Vb and VIb or C16 for IX, then shift the entire grid by the alternative Tokyo datum offset. Test VIb as intact and IX as partial. For Vb the opening contribution is missing. Test a single conservative 6 cm lower bound at F10 in place of the cluster.
* [Kurile Lake](kurile-lake-ko/README.md). Omit PRY, restore just the former location, test the 9.7–13.2 cm interval assuming no wash-in, or restore only the excluded Che84 entry as recorded. Check against the previous combined interpretation.
* [Oldoinyo Lengai](oldoinyo-lengai-2007/README.md). Remove D009 and D051 together and compare against the former ceilings.
* [Sunset Crater](sunset-crater-1085/README.md). Keep the 23 additional scoria localities and 15 newly corroborated stations in the occurrence archive. Test the potential overlap with the lettered series by omitting T30, T45, T49, T51 and T60 together. Also test swapping the locations of matched T stations for unregistered zone-12 sample proxies, without changing any thickness. The publication inputs stay fixed.
* [Hudson](hudson-1991/README.md). Omit all new stations together and the Phase I and Phase II groups separately. Test withholding Baguales and replacing it with the alternative figure position (45.406° S, 72.735° W). Omit El Alto and relax the minimum from 32 to 28 cm. Treat the pits as one field. Test omitting Río Cajón for possible overlap with K17, and omit Río Cofré, Torreones and Coihaique together for possible snow or soil effects.
