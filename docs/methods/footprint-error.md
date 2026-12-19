# When three perfect isopachs give the wrong ranking

**Two forecasts have the right volume and peak.** A matches the 1, 2 and 4 cm footprints exactly. B misses all three. Yet the integrated absolute thickness error of A is **6.82 times** that of B. The error in A concentrates where the reported contours say least about thickness.

[What a finite list can guarantee](footprint-limits.md) · [First calculation](../../benchmarks/contour_error.py) · [Independent check](../../benchmarks/contour_check.py) · [Tests](../../tests/test_contour_error.py)

![Radial thickness profiles and excess volume inside each radius. Forecast A crosses the reference at each measured level but puts 20.7 percent of the entire volume in excess inside the 4 cm disk.](footprint-error.png)

These are artificial smooth deposits on a plane. Each has a 50 cm peak and 0.688014 km³ of material. Each decreases strictly away from the same vent. The construction was selected after exploring several sets of rates, peaks and contour positions. It proves a possibility. It cannot estimate how often the ranking reverses on Earth.

## How the comparison works

Take a reference thickness $F$ and a forecast $G$, both nonnegative and with the same integral $M>0$. Use a common area measure and compatible units. A footprint consists of all locations with thickness at least $t$. Its overlap score is the intersection area divided by the union area. A score of one requires agreement up to area zero. Comparing the lines' lengths or the enclosed areas alone gives different information.

Calculate the share of the total volume placed in excess somewhere,

$$
D(F,G)=\frac{\int |F-G|\,dA}{2M}
       =\frac{\int (G-F)_+\,dA}{M}
       =1-\frac{\int\min(F,G)\,dA}{M}.
$$

Equal volumes make the excess and deficit balance. This is the total variation distance between the two normalized spatial volume distributions. It does not measure transport distance or require a deposit density. For unequal volumes report both totals and the separate excess and deficit. Normalizing each field to its own integral changes the question.

| Level | Radius for F and A (km) | Radius for B (km) | A overlap | B overlap |
|---|---:|---:|---:|---:|
| 1 cm | 68.958 | 73.033 | 1 | 0.89153 |
| 2 cm | 45.686 | 47.556 | 1 | 0.92288 |
| 4 cm | 25.425 | 24.347 | 1 | 0.91698 |

For A, the three measured boundaries also happen to be all the crossings of A and F away from the vent. Each intervening region has a single sign of error. The percentages below use the **whole volume** as denominator, including material outside the plot.

| Reference thickness | Volume of A minus F in the region |
|---|---:|
| Below 1 cm | −20.0161% |
| 1 to below 2 cm | +0.5112% |
| 2 to below 4 cm | −1.1878% |
| 4 cm and above | +20.6927% |

Positive differences sum to 21.2039% before rounding. For B the corresponding total excess is 3.1085%. The largest discrepancy in cumulative volume at a single radius can be smaller than $D$. Excesses and deficits in different annuli can cancel within that disk.

**A follow-up check.** After seeing these curves we tested additional doubling levels. At 0.5 cm the overlaps are 0.77522 for A and 0.99065 for B. At 8 cm they are 0.30867 and 0.95837. The 16 and 32 cm levels also favor B. These extra levels were selected with the answer visible. A prospective comparison must fix its levels and area coverage before reading outcomes.

## Reconstruct the profiles

For radius $r$ in kilometres and length $L=100$ km, take the nonnegative solution of

$$
(r/L)^2=x+\beta x^2/2,\qquad \beta=1/20,\qquad z=e^{-x}.
$$

Use nonnegative weights $w_k$ summing to one on the rates $1,2,5,10,64,256$. Define

$$
T(r)=H\sum_k w_k z^k,\qquad H=50\ \mathrm{cm}.
$$

Enclosed area has differential $\pi L^2(1+\beta x)\,dx$. Integrating to infinity gives volume $5\pi m$ in km³, where $m=\sum_k w_k(1/k+\beta/k^2)$. The factor 5 contains the conversion from centimetres to kilometres.

1. Solve for F using rates 1, 5, 10 and 256. In addition to the peak, impose the three thicknesses 1, 2 and 4 cm at $z=5/8,13/16,15/16$ respectively.
2. Solve for A with rates 2, 5, 10, 64 and 256. Impose the same four equations and match the integral of F.
3. Make an auxiliary profile G with rates 2 and 256 using the common peak and integral. Take $B=(4F+G)/5$. Every crossing of G at a requested thickness differs from that of F.

All these constraints are rational. The profiles are smooth even at the vent because $x$ is smooth in squared radius. The magnitude of the logarithmic thinning rate in $x$ is the weighted mean of $k$ with weights proportional to $w_k z^k$. Its derivative in $x$ is minus the weighted variance. Multiply that mean by

$$
\frac{dx}{dr}=\frac{2r}{L^2\sqrt{1+2\beta(r/L)^2}}
$$

to obtain the radial log rate. The two factors vary in opposite directions. Bounding them separately on intervals certifies a rate below 0.32 per km on the entire plane. From 24 km out, the radial log rate exceeds 0.0047 per km, including at the smallest of the measured radii. These are properties of the example. No geological prior follows from them.

## Check the arithmetic two ways

Run the following from the repository root or from the [portable methods selection](../../scripts/README.md#research-packets). Both commands work with the Python standard library, without survey files, fits or network access.

~~~sh
python -IS benchmarks/contour_error.py
python -IS benchmarks/contour_check.py
~~~

The first program uses rational elimination. Descartes' rule of signs bounds all positive roots of each difference polynomial. Distinct certified roots, including the peak at $z=1$, exhaust that count. Between them integrate the signed difference exactly apart from enclosed logarithms. With $d_k$ the signed differences of weights, the volume difference exterior to radius $r$, in units of $\pi L^2 H=5\pi$ km³, is

$$
\sum_k d_k z^k\left(\frac{1-\beta\log z}{k}+\frac{\beta}{k^2}\right).
$$

Divide this sum by $m$ for the share of the common volume. Each term before multiplication by $d_k$ increases in $z$. The code bounds the logarithm using the odd power series for twice the inverse hyperbolic tangent at $(1-z)/(1+z)$, after reducing the argument of the logarithm to $[1/2,1]$. A geometric bound accounts for the remaining terms. It takes absolute values separately between crossings.

A second derivation starts with separate coefficient matrices. It uses determinants, polynomial subdivision in the Bernstein basis and a polynomial approximation to $-\log z$ in $1-z$. It integrates from each crossing toward the centre. Equal totals remove the common outer endpoint. All relevant crossings have $z\ge1/8$, so after $N$ terms the logarithm remainder is at most $8(7/8)^{N+1}/(N+1)$. The difference of the two integrands before the log factor is bounded in magnitude by 2. With the factor included, 3 suffices to control the uncertainty in each root. Every point at which the integral is evaluated can affect two adjacent differences. The implementations share the manufactured model and mathematical assumptions. They independently resolve its crossings, slopes and integrals.

The [test file](../../tests/test_contour_error.py) checks that the resulting enclosures intersect and also integrates the rounded weights in 60,000 radial shells to 1,000 km. The last check is a finite numerical diagnostic. It gives $D\approx0.21203882$ and $0.03108464$. The unbounded-domain calculations give $0.21203884224$ and $0.03108464548$.

For the figure and tests in a full scientific checkout, use a new output filename.

~~~sh
python -m pytest -q tests/test_contour_error.py
mkdir -p results
python -m benchmarks.contour_plot --output results/contour-error.png
~~~

The [plotting program](../../benchmarks/contour_plot.py) draws only the first 180 km. The shaded strip spans the common measured radii. In the lower panel each ordinate is the forecast's cumulative volume inside a disk minus the reference's, divided by the whole volume. Both curves return to zero at infinity.

## What this changes in an evaluation

Report area overlap for the scientific levels of interest, total volume error, and the signed regional budgets separately. When a reference surface is available, compare the thickness fields directly on a common area grid and check numerical convergence. With a published contour set alone, first ask [how much discrepancy remains possible](footprint-limits.md) and which assumptions a tighter bound would need. In particular, identify the thinnest observed deposit and how the thick proximal region was constrained. Treat an unvisited region, a nondetection and erosion differently. No score creates a field observation.

This exercise changes no catalogue observation, estimator, [contour support rule](supported-isopachs.md) or prospective evaluation. It addresses spatial error at **known equal volume**. [Inferring an unknown total from sparse observations](../research/work/extent.md) is a separate problem.
