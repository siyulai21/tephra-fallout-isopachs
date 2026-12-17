# Can the sea floor distinguish the two longitudes?

17 December 2026 UTC. Extension of the [source design](PLAN.md) after reading Tyro forms 3-0206 and 3-0225 and the van Weering report, before looking up elevations. Treat 1954 and 1990 m as two reported sampling depths at 84-27. Retain their full interval as compatible, without identifying either recovery with the later sample.

Use the registered NOAA ETOPO 2022 surface tile N00E105 at 15 arc seconds, original signed elevations. At 4.46° S test both 117.8° E and 118.8° E. Report nearest cell and bilinear depth at each point. Bound possible bilinear depth by all contributing cell centres for these nested rectangles around each point, in degrees of latitude and longitude respectively.

1. ±0.005 and ±0.05 for rounding at the stated precision.
2. ±0.05 and ±0.05 to allow several kilometres of station uncertainty.
3. ±0.15 and ±0.15 as a stress test for much larger offsets.

Check nearest and bilinear depths at the four positions with explicit depth on the G1C T-42 CTD and G6 station 5 CTD, BX and PC lines of van Weering's tables. Take the largest absolute point residual over both methods and all four lines or 200 m, whichever is greater, as a deliberately broad screening allowance. Include the suspect box longitude. Show the effect of the 200 m floor alone as well. These choices test sensitivity to large errors. They supply no probabilistic error model.

Call one candidate disfavoured by depth only if its entire second envelope misses the expanded interval while the other overlaps even at rounding precision. Otherwise leave the depth comparison inconclusive. Report whether the third envelope changes this reading. A compatible range is a necessary check only. The grid may share sounding sources, smooth steep relief or omit a feature, the ship may drift and the recorded depths may be uncorrected. No bathymetric result can assign an identifier, date, thickness or depositional process. Keep any subsequently located station records separate from this test.
