# Does the full survey determine the held-out directional basis?

[Survey and engine ledger](README.md) · [All 274 checks](directions.csv) · [Independent implementation](../../../../benchmarks/wrapped_angular/calibration_lineage_direction.py)

**In 18 folds an active full survey falls back to the polar basis after observations are withheld.** This happens at Askja, El Chichón, Minoan and Sakurajima An-ei. Only nine of their 16 geographic training sets and five of their 16 quadrant training sets retain the directional terms. All four outer-distance training sets retain them.

| Survey with active direction | Active training sets | Populated training sets |
|---|---:|---:|
| Askja | 5 | 9 |
| El Chichón | 4 | 9 |
| Minoan | 3 | 9 |
| Sakurajima An-ei | 6 | 9 |

In all 25 other surveys every full fit and every training subset uses the polar basis. Even the 146 full or split decisions on the older polar-default engines would have zero local support under the later criterion. The [source inventory](rosters.csv) supplies the software default. The [archive](https://github.com/siyulai21/tephra-fallout-isopachs/tree/61df518fd05b28c0ea04cea0beaa04af0586c3d4) supplies the effective fitted mode. These data do not identify a command-line override when two requests yield the same mode.

## Could a withheld coordinate change the basis through the publication wrapper?

The [wrapper](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/report.py#L240-L256) resolves a local-direction request on the entire survey. If the survey is inactive, it passes the polar mode into the deleted fits. Otherwise each [training fit](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/fitting.py#L85-L118) makes its own decision. The same site set, fixed vent, geographical transformation and local-direction criterion are assumed throughout.

For a distinct disk position $x_j$ in kilometres, set

$$
w_j=\max(0,1-\|x_j\|^2/144)^2,\qquad
z_j=\frac{x_j}{\sqrt{9+\|x_j\|^2}}.
$$

Give each position one weight even if it has several readings. Form the centered weighted scatter $A=\sum_j w_j(z_j-\bar z)(z_j-\bar z)^T$, taking $A=0$ if the weight sum is zero. With eigenvalues $a,b$, the [implemented support](https://github.com/siyulai21/tephra-fallout-isopachs/blob/61df518fd05b28c0ea04cea0beaa04af0586c3d4/src/empirical_isopach/models/wrapped_angular/geometry.py#L41-L56) is

$$
\max\left(0,\frac{a}{a+2}+\frac{b}{b+2}-1\right)
=\max\left(0,\frac{\det A-4}{\det A+2\operatorname{tr}A+4}\right).
$$

Fewer than three positively weighted positions have rank at most one and therefore zero support. For each vector $v$,

$$
v^T A v = \min_{c\in\mathbb R}\sum_j w_j(v^T z_j-c)^2.
$$

Adding positions adds only nonnegative terms to this objective for every $c$. Hence the scatter increases in positive-semidefinite order. The two ordered eigenvalues cannot decrease, nor can the support. Duplicate copies contribute no additional site. **Every subset of an inactive survey is inactive.** Thus in exact arithmetic the wrapper makes the same activation decision as fitting on the training coordinates alone. This checks one possible dependency. It says nothing about choices of vent, fold design, station selection, measurement dependence or prior development using the same surveys.

## Independent checks

We use the recorded training row IDs to read longitude and latitude from each historical fitting table. This step preserves repeated coordinates while ignoring pseudo rows. The check excludes forecast values and observed thicknesses. It independently constructs points on the authalic disk using WGS84 semimajor axis $6378.137$ km, flattening $f=1/298.257223563$ and $e^2=f(2-f)$. Write

$$
q(s)=(1-e^2)\left(\frac{s}{1-e^2s^2}+\frac{\operatorname{atanh}(es)}e\right),\quad
R=6378.137\sqrt{q(1)/2},\quad \sin\beta=q(\sin\varphi)/q(1).
$$

Let $u$ be the unit vector at authalic latitude $\beta$ and observed longitude, $u_0$ its counterpart at the vent, and $E,N$ orthogonal unit east and north vectors there. The disk coordinates are

$$
x=R\sqrt{2/(1+u^Tu_0)}\,(u^TE,u^TN).
$$

These coordinates already undo the axis stretch of the ellipsoidal Lambert image. The archive comparison excludes points with $1+u^Tu_0\le10^{-12}$ by raising an error. None occurred. We calculate $\det A$ directly from weighted centered products and independently from positive triangle terms,

$$
\det A=\frac{1}{W}\sum_{i<j<k}w_iw_jw_k\det(z_j-z_i,z_k-z_i)^2,\qquad W=\sum_j w_j>0.
$$

For the second formula, build a matrix with rows $\sqrt{w_j}(1,z_j^T)$. The determinant of its Gram matrix is $W\det A$ by the Schur complement. Cauchy–Binet expresses the same determinant as the sum of squared three-row minors. The nonnegative form helps detect cancellation in nearly collinear data.

### Numerical limits

We retain disagreement, near-threshold and arithmetic flags for each row. The calculation checks nearest radius within $10^{-7}$ km, recorded support within $10^{-8}$ and the two determinants within $10^{-10}$ absolute or relative tolerance. It flags either determinant within $10^{-7}$ of four, any switch disagreement, any distinct pair within $10^{-7}$ km or any position within $10^{-7}$ km of the 12 km taper boundary.

No sensitivity or discrepancy flags occurred. The closest determinant to four was 3.9917944104 at Askja quadrant 2. The largest absolute differences were $2.57\times10^{-11}$ km or less for the nearest radius, $1.82\times10^{-12}$ or less for directional support and $3.56\times10^{-15}$ or less between the two determinant calculations. These are floating-point diagnostics. They cannot prove exact equality of the full design, angular prior, fitted coefficients or forecast distributions. Replays require identical categorical flags, modes, row counts and identifiers. They allow numerical column differences of $10^{-9}$ absolute or $10^{-10}$ relative tolerance for platform effects.
