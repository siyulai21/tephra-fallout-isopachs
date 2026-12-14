# Independent check of the constrained solutions

This supplement to the [registered oracle](PLAN.md) was specified while the calculations were running, after seeing completion times and file sizes but before examining the approximation errors. It leaves the registered floors and checks unchanged.

For each grid, layout, transported mean family, scale and angular power, independently rank all 882 components by their saved primal bounds. Audit the first minimizing shape in each group. There are 576 such winners. Read the saved coefficients and multiplier. Rebuild the true field from gamma densities and a directly evaluated von Mises density on the saved radii. Recreate the model from the training coordinates without reading a fitted survey. Use a separate squared radius calculation $R^2=2P^{-1}(d/2,0.999)$, with $P$ the regularized lower incomplete gamma function.

## A lower bound without a matrix factorization

Write $x=t-\mu$ for the target departure from this transported mean. For any test vector $r$ with $p=\lVert r\rVert_W>0$ and any coefficient vector $\gamma$ of norm at most $R$, weighted Cauchy–Schwarz gives

$$
\lVert x-B\gamma\rVert_W
\ge \frac{r^\mathsf{T}W(x-B\gamma)}{p}
\ge \frac{r^\mathsf{T}Wx-R\lVert B^\mathsf{T}Wr\rVert_2}{p}.
$$

Use $r=x-B\beta$ from the saved candidate and take the maximum of zero and the last expression as $L$. Use zero when $p=0$. At an exact optimum the supporting residual gives equality, since either $B^\mathsf{T}Wr=0$ or the gradient is a nonnegative multiple of $\beta$ on the sphere. For an independent upper bound $U$ use the residual norm after radially bringing any slightly infeasible $\beta$ back inside the ball. No QR or singular value decomposition enters this check.

The inequality is for the selected transported mean. It does not by itself bound the minimum over other shapes. That part of the primary assessment uses all componentwise dual limits. Keep the saved primal and dual limits of each selected shape separate from those minima.

## Diagnostics

Let $N=\lVert\sqrt W B\rVert_F$, $b=\lVert\beta\rVert_2$, $a=\lVert x\rVert_W$ and $\lambda$ be the archived multiplier. Record the following normalized residuals.

| Check | Residual |
|---|---|
| Stationarity | $\lVert B^\mathsf{T}Wr-\lambda\beta\rVert_2/[1+N(a+Nb)+\lambda b]$ |
| Feasibility | $\max(0,b/R-1)$ |
| Complementarity | $\lambda\lvert R^2-b^2\rvert/(1+\lambda R^2)$ |
| Reconstruction of the singular-value result | $\lvert p-\text{saved primal RMS}\rvert/(1+p)$ |

Flag any residual above $10^{-10}$. Also flag any absolute difference between $L$ and $U$ above $10^{-7}$ log RMS, or a saved endpoint for the winning shape more than $10^{-7}$ from that small interval. Retain the flags even if a registered check passed. These are floating-point consistency tests. They do not supply directed-rounding certificates or bounds on the continuum deposit.
