# A sharper derivative bound for the one unresolved spacing comparison

[Earlier spacing experiment](../spacing/README.md) · [Spatial Jensen proof](../spacing/PLAN.md) · [Chart geometry](../../borshchevo/ENVELOPE.md)

## Scope and exposure

This is an **explicitly post hoc** sensitivity of the archived approximation $Q$ to the previous bound on the regional basis change. Eleven of the twelve [registered comparisons](../spacing/survival.csv) placed the reported or hypothetical threshold above the 97.5th percentile. Only the 1.35 cm lower rounding endpoint and 1 km disk remained open. The numerical interval for the computed upper bound lay entirely above 2.5%, extending from about 2.5107% to 2.5229%. A more precise integration of that same bound could not restore a strict conclusion.

Address that one case only. Leave the earlier records and classifications intact. Use the unchanged co-located and spacing archives. No new posterior fit or change to the allowed averaging mechanisms, shared spatial process or 1 km position assumption enters this calculation. Keep any [unscreened result](../unscreened/PLAN.md) separate. The primary source and interpretation of the reported mean remain [uncertain](../SOURCES.md).

## Derivative in the physical chart

Use the scaled Cartesian Lambert coordinates, model diameter $D=2(6371.007180918)$ km and the same 1.10 km chart displacement bound $d$ for a 1 km geodesic displacement. The registered chart radius $r_0$ is about 2225.913 km. Require $r_-=r_0-d>2224$ km, $r_+=r_0+d<2228$ km and $r_-$ above the inner continuation. The straight segment from the nominal chart point to any candidate point in the disk stays within this radial range. The [fitted basis](https://github.com/siyulai21/tephra-fallout-isopachs/blob/4fcad0315a1d591d52abdaba7d6ad77aa357c3fe/src/empirical_isopach/models/wrapped_angular/geometry.py#L222) is wrapped with no extra local directional columns. The intercept is constant. All remaining columns share a common angular vector at each radius, because the separate inner modification of the radial mean is absent.

Write $a\in\{1,2\}$ for the amplitude, $s_0\in\{3,12,48,192\}$ km for the scale, $p\in\{1,2\}$ for the power and $l\in\{3,12,48,192,768,3072,12288\}$ km for a radial band. Put

$$
g_l=\frac{r^2}{r^2+l^2},\quad
h=\frac{r\sqrt{1-r^2/D^2}}{\sqrt{r^2+s_0^2}},\quad
\zeta=r\frac{d\log h}{dr}=
\frac{s_0^2}{r^2+s_0^2}-\frac{r^2}{D^2-r^2}.
$$

The two terms in this difference are nonnegative. Thus

$$
|\zeta|\le\max\left\{\frac{192^2}{2224^2+192^2},
                 \frac{2228^2}{12742^2-2228^2}\right\}<0.032.
$$

Represent each sine and cosine pair as two real coordinates of $v_m=w_m h^m e^{\mathrm i m\theta}$ with fixed real heat weights $w_m$ for $m=0,\ldots,8$. The order-zero term contributes one coordinate. Let $n=v/\|v\|$ and $N^2=T=1+\sum_{m=1}^3h^{2m}m^{-2p}$. Up to a common permutation, each band of the probe vector $b$ is

$$
b_l=\frac{a}{\sqrt3}g_l N n.
$$

Write $E_w$ for the mean with weights proportional to $w_m^2 h^{2m}$ and $E_v$ for the mean under the finite reference spectrum in $T$. Require both second moments of $m$ below 1.3 at $h=1$. Multiplication by the decreasing weights $h^{2m}$ for $0<h\le1$ can only lower those moments. Also $T\le85/36<2.4$. Then

$$
r\partial_r\log N=\zeta E_v m,\qquad
r(\partial_r n)_m=\zeta(m-E_wm)n_m,\qquad
(\partial_\theta n)_m=\mathrm i m n_m.
$$

The real inner product of the radial and angular derivatives is zero for every harmonic pair. This uses matched cosine and sine amplitudes and their **joint** inclusion. The derivative of $N g_l$ is real, so it preserves the same orthogonality. There are no cross terms between bands in the squared Euclidean norm of the full feature vector.

In the radial direction $n$ and $\partial_r n$ are orthogonal. Using $r\partial_r g_l=2g_l(1-g_l)\le1/2$, the squared derivative times $3r^2/(a^2 T)$ in one band is at most

$$
(1/2+0.032\sqrt{1.3})^2+0.032^2(1.3)<0.29.
$$

In the transverse direction $r^{-1}\partial_\theta$ the corresponding bound is $1.3g_l(r_+)^2$. Unit physical speed in the chart means $(dr)^2+(r\,d\theta)^2=1$ per unit path length. Orthogonality thus bounds the squared operator norm times $3r^2/(a^2 T)$ by

$$
\max\left\{7(0.29),\ 1.3\sum_l g_l(r_+)^2\right\}
=1.3\sum_l g_l(r_+)^2.
$$

The first four steps all exceed 0.99 throughout this radial range. The comparison is between **sums** of the directional bounds. A small distal-band step need not have an angular derivative larger than its radial derivative. Integrating along the segment gives the uniform displacement bound

$$
\boxed{\Delta_b'=\frac{ad}{r_-}\sqrt{1.04\sum_l g_l(r_+)^2}.}
$$

## Conditioning and spatial correlation

The orthogonality claim applies to the prior basis in Euclidean coefficient coordinates. The posterior does not need independent radial and angular changes. Use the [original conditioning identities](../spacing/PLAN.md) with the full training covariance $K$, including preservation, observation error and the $10^{-9}$ regularizer. The regional basis and local process are independent before conditioning. Their contributions generally correlate afterward.

In the earlier notation, retain the old transport bound $D_\mu$, the same Matérn chord-displacement limit $G$, vector $d_\mathrm{loc}$, coefficient $\alpha=K^{-1}(y-\mu)$ and $\lambda=K^{-1}h_0$ with **both** covariance terms in $h_0$. For nominal common-field standard deviation $s$ and $F=f\sigma^2$, substitute

$$
D'=D_\mu+\Delta_b'\|B^\mathsf{T}\alpha\|+F d_\mathrm{loc}^\mathsf{T}|\alpha|,\quad
(\delta')^2=(\Delta_b')^2+2F[1-k(G)],\quad
e'=\frac{\Delta_b'\|b_0-B^\mathsf{T}\lambda\|+
             Fd_\mathrm{loc}^\mathsf{T}|\lambda|}{s}.
$$

The bound on the conditional increment variance first uses contraction under conditioning of the **whole** contrast. Independence is used only for computing its prior variance. The common-site regression identity for $e'$ contains the residual basis $b_0-B^\mathsf{T}\lambda$ because it subtracts the full training covariance projection. Thus it retains the effect of posterior cross-covariances. Keep the original signs in $L'=\min(\delta',e'+F[1-k(G)]/s)$ and $H'=\min(\delta',e')$. No change in position metric, survey geometry or spatial correlation length is allowed.

## Checks and decision fixed before recomputation

1. Check the scalar inequalities by rational bounds. Require the original roster, both spectral second moments, the quoted radial domain and zero local directional support. Use the earlier production source tree. Check explicit radial and transverse derivatives against centred finite differences with 0.001 km steps for all 16 scale, amplitude and power triples at $r_-,r_0,r_+$ and eight bearings spaced by 45° from north. Require both discrepancies below $10^{-8}$ per km in Euclidean norm, inner product within $10^{-12}$ of zero after normalizing the **analytic** columns and the analytic derivative bound respected to $10^{-10}$ per km. Include a manufactured example showing that omission of one member of a harmonic pair can invalidate orthogonality.
2. Verify [the spacing receipt](../spacing/receipt.json) SHA-256 `248b23b0fbe26b19e4dd3139c2342462c117fbabcc3a1c5034c69963834ce919` and its full inventory and nominal controls. For every component require the new displacement, variance, slope and mean limits to be no larger than the old ones within $10^{-9}$. Use the same positive-slope guard $s>\delta'$ and check the new limits on all eight saved 1 km probes to $10^{-8}$. Preserve any failed check.
3. Use the existing monotone sums with 8,192 cells once at 1.35 cm and 1 km. Include both signs, the original eight adaptive checks at that threshold and radius, the eight sampled one-bed comparisons, and the outer $10^{-9}$ allowance. Require bracket widths and adaptive agreements within $10^{-9}$. Require the new interval nested in the old one to $10^{-9}$. The strong high miss requires the widened upper endpoint strictly below 0.025. Otherwise keep it open. Do not alter the analytical bound or choose a new threshold or radius in response.
4. Preserve script and input identities, derivative and probe checks, limits and numerical errors. A failed guard withholds interpretation. These are analytical inequalities with floating-point sensitivity checks. They cannot show that any set of locations or any pattern of preservation was realized at this site.
