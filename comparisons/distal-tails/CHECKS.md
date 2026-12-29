# Checking the spatial assumption

[Distal design](PLAN.md) · [Matched geographic comparison](GEOGRAPHY.md)

## What makes this a spatial exponential?

Suppose the map spans area $M$, the anchor encloses $c=A(t_*)$ and $k>0$. Sample a point uniformly by area on ground where the mapped column is thinner than the anchor. Provided no single thickness there occupies positive area, its rank $q=A(T)$ is uniform on $[c,M]$ by the probability integral transform. The new thin columns therefore integrate to

$$
10^{-5}\int_c^M t_* e^{-k(\sqrt{q}-\sqrt{c})}\,dq
=2\times10^{-5}\int_{\sqrt c}^{\sqrt M} x t_* e^{-k(x-\sqrt c)}\,dx.
$$

This is the exponential part of the [released calculation](../../docs/methods/wrapped-volume.md) in km³, with the same full core retained. The rank includes every disconnected patch. A ring and a narrow lobe can have the same area.

A plateau of thin deposit breaks the identity. Assigning every tied column to the largest area in its rank interval gives too little volume. For a cell interpolated bilinearly in log thickness, a level occupies positive area only for a constant cell. Check the four corners, including cells spanning north. The [tests](https://github.com/siyulai21/tephra-fallout-isopachs/blob/d317c468ea8a4a73135f3886cc95ff0c9b1e2857/tests/test_distal_tails.py) include this failure, an exact exponential, a thick plateau and an annulus beyond a gap.

### A survey can favour the worse volume

On a hypothetical disk with $x=\sqrt A$ in km from 0 to 3, retain a common core through $x=1$ at 1 cm. Let the direct exterior be $D=e^{-2(x-1)}$ cm and the rival $R=e^{-(x-1)}$ cm. Suppose truth follows $R$ to 1.1, then mixes linearly to $D$ at 1.2 and follows $D$ thereafter. Every noiseless bed in the first tenth favours $R$. Direct volume error is confined to an annulus of area 0.44 km² with differences under 1 cm. Yet the two proposals differ by $1.4814$ cm km² in their integrals, more than twice that bound. The direct volume is closer. This example works with exact continuous ranks and no measurement error.

## Additional descriptive check at 1 cm

The first three results and the field log at Katalla motivated this check, after the main design. At the fixed 1 cm threshold of the [original comparison](../novarupta-1912/EXPONENTIAL.md), count disagreements between the two predicted footprints and compare them with what the records resolve. Keep the full paired comparison. In addition, summarize measured errors where **both forecasts** fall below 1 cm. A station outside the fitted anchor need not fall in this group.

Treat measured values of exactly 1 cm as reaching the contour. Minima and interval lower endpoints at least that large establish inclusion. Upper bounds and interval upper endpoints strictly below it establish exclusion. Keep an upper endpoint equal to 1 cm unresolved when the lower endpoint is smaller or missing. Show the field classes separately. These are deterministic point comparisons. The [released scores for minima](../../docs/methods/reported-minimum-fitting.md) use exceedance probabilities, which a rank transformation of a median does not supply.
