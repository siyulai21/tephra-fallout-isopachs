# What can footprint agreement guarantee?

[Worked example and definitions](footprint-error.md) · [Sharp error bounds from two full contour maps](paired-isopachs.md) · [Executable controls](../../tests/test_contour_error.py)

Let $F,G\ge0$ be integrable thicknesses on a common area measure $\mu$, each with integral $M>0$. Use the **filled footprint at or above** a positive thickness. Let $I(t)$ and $U(t)$ be the intersection and union areas at threshold $t$. Where the union is nonempty in area write $J(t)=I(t)/U(t)$. We seek to limit $D=\int|F-G|\,d\mu/(2M)$.

## All levels

Horizontal slicing of the minimum and maximum gives

$$
M(1-D)=\int_0^\infty I(t)\,dt,\qquad
M(1+D)=\int_0^\infty U(t)\,dt.
$$

Thus the **union-area-weighted** overlap across the continuum of levels is exactly $(1-D)/(1+D)$. Each level also carries its thickness increment. Averaging a few equally weighted scores lacks this identity.

If every occupied level has $J\ge j$, then $D\le(1-j)/(1+j)$. For $0<j<1$ equality is possible even with concentric disks. For $0<t\le1$ prescribe the two footprint areas as $1,j$. For $1<t\le1+1/j$ prescribe them as $j^2,j$. Above that use zero. The two descending area curves define nonincreasing radial steps. Each volume is $1+j$, and $I=jU$ throughout.

## A list of measured thresholds

At $0=t_0<t_1<\ldots<t_K$ put $\Delta_i=t_i-t_{i-1}$ and use a subscript for a value at the measured level. Since $I$ decreases,

$$
D\le1-\frac{1}{M}\sum_{i=1}^K\Delta_i I_i.
$$

This uses the **absolute intersection areas**. Knowing that every reported score is one can leave the right side close to one. To see the role of peak height, fix nested common disks of positive finite area and take the lowest step function satisfying their thresholds. Its volume $B=\sum_i\Delta_i I_i$ must not exceed $M$. Put any excess uniformly on the top disk of F and on a much smaller concentric disk of G. The measured footprints are unchanged. As the smaller disk shrinks, common volume tends to $B$. The peak of G grows without bound when $M>B$. The [smooth counterexample](footprint-error.md) also tests a fixed peak.

## A bound using level spacing and the two missing ends

Suppose $t_{i+1}=q t_i$ with $q>1$ and $J_i\ge j>0$ at all measured levels. Define the amount of the union field $\max(F,G)$ missed by the following accounting as

$$
E=\int_0^{t_1}[U(t)-U_1]\,dt+\int_{q t_K}^\infty U(t)\,dt.
$$

The first term is the volume outside the lowest measured union. The second is the volume **in excess of** $q t_K$. It starts one geometric step above the top level. Use independent evidence or a defensible bound on both terms. Missing measurements at the two ends leave them unknown.

Below $t_1$ retain the baseline $t_1 U_1$. In each successive interval up to $q t_K$, use its width $(q-1)t_i$ times its lower-threshold union area as an upper rectangle. Then

$$
M(1+D)-E\le t_1 U_1+\sum_{i=1}^K(q-1)t_i U_i
=q\sum_{i=1}^K\Delta_i U_i
\le\frac qj M(1-D).
$$

Rearranging gives

$$
D\le\min\left(1,\frac{q-j+jE/M}{q+j}\right).
$$

For exact overlap, a doubling series and $E=0$, the bound is **one third**. If the two missing ends together may contain as much as 30% of $M$, the guarantee weakens to $D\le0.4334$ (rounded upward). A finite list of contours alone does not justify setting $E=0$.

### When the bound is sharp

**Unrestricted maps.** Write $e=E/M$ with $0\le e<2$. On a region of area one let $H=t_K(q+ej/2)/(1-e/2)$. Divide the region into two equal halves. On one, set F to $H$ throughout and G to $t_K$ on fraction $j$, zero elsewhere. Exchange the roles on the other half and set both to zero off the region. Each $J_i=j$, $M=(H+jt_K)/2$ and $E=H-qt_K$. Substitution attains the bound. This construction need not respect any common ordering of locations.

**Concentric nonincreasing maps with $j=1,E=0$.** For at least two levels take $t_1=1$ and $t_2=q$. On a disk of area one and the next annulus of area $q$ use

$$
F=(q+q\delta,\ q-\delta),\qquad G=(q^2-q\delta,\ 1+\delta)
$$

with $0<\delta<(q-1)/2$. Set both to zero outside. The two levels agree, each integral is $q(1+q)$, and $D=(q-1-2\delta)/(q+1)$. This tends to the bound. For more levels insert a common central disk of arbitrarily small positive area at height $t_K$ and shift both original regions outward in the area coordinate. The same limit holds. The construction establishes a supremum for this class. It gives no sharpness claim for a prescribed nonunit overlap, fixed smoothness or fixed slopes.

**One common radial footprint.** At $K=1,j=1,E=0$ the sharp maximum for a common radial ordering is smaller. Scale the footprint to area one and the threshold to one. The fields vanish outside and inside have the form $1+(q-1)f$ and $1+(q-1)g$, where $0\le f,g\le1$ have the same mean $p$. Then $\int\min(f,g)\ge\int fg\ge p^2$. The last inequality follows by integrating $(f(x)-f(y))(g(x)-g(y))\ge0$ over pairs of points. Thus

$$
D\le\frac{(q-1)p(1-p)}{1+(q-1)p}
\le\frac{\sqrt q-1}{\sqrt q+1}.
$$

Equality holds at $p=1/(1+\sqrt q)$ with $f$ the indicator of the inner disk of area $p$ and $g$ constant at $p$.

## Can a bad contour score be cheap?

At one threshold $t>0$ let $S=U(t)(1-J(t))$ be the area with opposite classifications. For $0<\eta<t$ any disagreement outside a margin of $\eta$ about the reference threshold costs at least $\eta$ in absolute thickness. Therefore

$$
2MD\ \ge\ \eta\left[S-\mu\{|F-t|\le\eta\}\right]_+ .
$$

For **one fixed reference** with positive footprint area and zero area exactly at the threshold, overlap bounded away from one implies a positive cost. The margin area tends to zero as $\eta$ decreases. On the other hand an extensive nearly flat bed can give a poor overlap for a small thickness error. An area or level error estimated for one reference need not transfer to a different deposit.

Radial slope evidence can add information. For example, suppose continuous profiles cross $t$ at radii $r_1<r_2$ on the plane and are absolutely continuous on that annulus. If both thin at a rate of at least $a>0$ per unit radius almost everywhere **throughout** the annulus, their difference has one sign and magnitude at least $a(r_2-r_1)$ there. Thus

$$
MD\ge\pi a(r_2-r_1)(r_2^2-r_1^2).
$$

Knowing a slope only at the crossing does not imply this bound. Nor does the radius ratio supply the physical scale of the annulus.

## Why more levels alone may still fail to identify a map

For the [three profiles](footprint-error.md), keep F and A fixed and take $B_\epsilon=(1-\epsilon)F+\epsilon G$ with $0<\epsilon\le1$. Every measured overlap is strictly worse than A's, while $D(F,B_\epsilon)=\epsilon D(F,G)$. The error ratio has no finite upper bound as the overlap gaps tend to zero. This is compatible with the margin result.

An analogous construction works for **any fixed finite list** of $K$ distinct positive levels below a peak $H$. Use the same radial coordinate $x$ with $\beta>0$ and $n\ge\max(K+3,6)$ distinct positive rates $\lambda_a$ in any interval of positive width within $(0,\infty)$. Start with strictly positive weights summing to one. Choose $L$ to set the desired common volume, and keep it fixed. Write $x_i>0$ for the reference crossings and $v_a=1/\lambda_a+\beta/\lambda_a^2$.

* To make A, perturb the weights in a nonzero direction orthogonal to the all-ones row, the row $v$, and the $K$ rows $(e^{-\lambda_a x_i})_a$. There are more unknowns than constraints. A sufficiently small fixed change leaves every weight positive. It preserves the peak, volume and crossings. Linear independence of distinct exponentials gives a nonzero spatial error.
* To make B, preserve only the first two constraints while changing the value at every crossing. Each crossing really supplies an additional condition on that subspace. Otherwise $\lambda^2 e^{-x_i\lambda}$ would agree with a quadratic at six distinct positive arguments. By Rolle's theorem its third derivative would vanish at least three times. That derivative is $-x_i e^{-x_i\lambda}(x_i^2\lambda^2-6x_i\lambda+6)$, with at most two distinct roots. A finite union of proper linear subspaces cannot cover the whole space of allowable changes. Take a direction outside the union and scale it down to obtain an arbitrarily small positive error.

This proves a ranking ambiguity even with a finite interval of decay rates. It provides no uniform lower bound on the **absolute** error of A as the number of levels increases.

Conversely if the two profiles together use at most $n$ distinct rates in a common known coordinate, a nonzero difference has at most $n-1$ distinct zeros. Multiply by the inverse of the slowest exponential and differentiate to remove the constant. Induction and Rolle's theorem give the claim. With a common peak, $n-1$ common positive interior levels then force identical profiles. That conclusion depends on independently justifying the limited family. It cannot be inferred from a good fit to the measured footprints.
