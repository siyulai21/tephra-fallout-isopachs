# What does an empty place in a survey notebook mean?

**With a complete visit list, a known threshold and every detection retained, omitting non-detections loses no information in this experiment.** Every missing result can be recovered as a limit. Without a visit record the same blank may mean the search never took place. If the list contains only sites where ash was found, interpreting every other location as a limit would introduce evidence the survey never supplied.

[Design at the original revision](https://github.com/siyulai21/tephra-fallout-isopachs/blob/0077b8be7aa4a23e95660fbdeb7bebb82d5f0324/comparisons/wrapped-angular-covariance/volume-prior/diffuse/reporting/effort/PLAN.md) · [Assumptions and formulas](PLAN.md) · [Full comparisons](surveys.csv) · [Replay](#replay)

## What the three layouts tell us

The [known-effort study](../information/README.md) compared two synthetic fallout deposits of 50 and 121.31 km³. For the primary test take the broad one as true. Each layout has 72 inner and 24 outer sites. A reading has independent normal error of 0.4 in natural log cm. The detection limit is 2 mm. In each experiment let the smaller rival change its overall thickness to make the reported observations as difficult as possible to distinguish in expectation.

![The 96-site survey favors layout 72437 for all four stages of record loss. The outer 24 sites considered alone favor layout 191411. The two panels use different scales.](effort.svg)

Each bar gives the **expected log likelihood ratio in favor of the truth**, in nats. More separation means more evidence on average. A loss of half the information does not imply twice as many classification errors. The [repeated survey study](../README.md) asked about error rates with particular priors.

| Record available for the 96 planned sites | 72437 | 191411 | 333667 |
|---|---:|---:|---:|
| All visits, all limits (`complete`) | 1.059017 | 0.933238 | 0.724491 |
| All visits, no limits saved (`omitted`) | 1.059017 | 0.933238 | 0.724491 |
| 50% chance of a visit, results always saved (`visits`) | 0.529508 | 0.466619 | 0.362245 |
| Same effort, only detections saved (`sparse`) | 0.443628 | 0.383250 | 0.301232 |
| Same retained detections, use only conditional depths (`halfmarks`) | 0.248321 | 0.204417 | 0.187541 |

The order **72437, 191411, 333667** survives all three primary comparisons (`complete`, `sparse` and `halfmarks`). The smallest primary margin is 0.016876 nats. The order survives all 15 reporting rules for the full survey after adjusting the rival scale, for either truth. Only three layouts of two exposed shapes were tested.

* A 50% independent visit chance halves all expected information if the complete result of each visit survives. On the broad truth, merging unvisited sites with visited non-detections costs another 16.2–17.9% of the remaining separation. With a known frame the absence of a saved detection is still informative. The rival must predict how often such blanks occur.
* Conditioning on which sites supplied a detection removes another 37.7–46.7% relative to `sparse`. The two likelihoods can use **exactly the same rows**. Only `sparse` uses the known list of opportunities. These losses compare separate best fits and cannot be read as a decomposition at one fixed shift.
* Dropping a threshold label is a different loss. Suppose every site is visited and the cutoff is independently assigned as 1 or 4 mm with equal probability. All detections survive. Erasing the cutoff costs 8.2–9.1% of the full-survey broad-truth separation compared with keeping it. Knowledge of the mixture does not restore the missing labels.

## Adding distant sites and visiting them alone

In the complete survey of layout 72437 the outer 24 by themselves give 0.120688 nats after adjusting the rival scale. **Adding** them to the inner 72 gives 1.039229 extra nats. The difference, 0.918541, is the cost of fitting the two regions with one common scale. Even under `halfmarks` the corresponding gain is 0.244857, of which 0.216411 comes from the shared scale. [All 90 gains](gains.csv) include this cost as `shared_cost`. The full-survey gain and the score for the outer stations alone answer different design questions.

The order has limits. On the outer stations alone and with a free rival scale, 191411 leads in every experiment. For the broad truth the order of 72437 and 333667 there reverses when all limits survive but each detection has only a 50% chance of retention. The two scores are 0.091688 and 0.091672 nats. The gap of 0.00001583 clears the numerical criterion and is small in practical terms. At **fixed** scale with the smaller truth, conditioning on the detected sites also changes the full-survey order. Layout 333667 scores 0.36010 from the conditional depths alone against 0.35400 for 191411 with all sites visited. After optimizing the rival their order changes back.

[Every pairwise gap](gaps.csv) is left minus right. `gain` compares adding the outer two rings to the first six. For either truth adding these rings gives the highest gain at 72437 in every profiled comparison. Treat differences in expectation separately from uncertainty under a single realized survey.

## What can be learned without reliable effort estimates?

At each site let $s$ and $r$ denote the true and rival chances of crossing the detection threshold. With visit probability $v$ and respective probabilities $a,b$ of saving a detection or a limit, the status probabilities depend only on $A=va$ and $B=vb$. The saved detection probability is $As$ and the saved limit probability is $B(1-s)$. A survey with half the sites visited in expectation and only detections retained (`sparse`) leaves exactly the same observed law as one visiting all sites, omitting limits and losing half the detections at random (`missed`). Visit records could distinguish the mechanisms.

With an unverified sampling frame but the detection locations given, use the **normalized detected-depth distribution at each observed site** if visits are independent of the latent reading and retention within that category is independent of depth. With a single known threshold a site's measured log depth is then distributed as a truncated normal. In these calculations we evaluate its expected information **before** the survey. That is why each term is multiplied by the probability that the site supplies a value. A real conditional likelihood uses one term per retained observation. Real opportunity counts or visit probabilities cannot be recovered from this calculation.

### A bound with a known frame

Suppose the rival can pick its own effort and retention rates independently at each site. It can mimic any two saved-category probabilities no greater than $r$ and $1-r$ respectively. In particular, it can take a visit probability of one and choose retention within each category separately. Let $P$ and $Q$ be the true saved probabilities. The minimum status divergence in `flexible` and `flexible0` is

$$
\begin{cases}
D_{\rm Ber}(P\Vert r) & P>r,\\
D_{\rm Ber}(Q\Vert 1-r) & Q>1-r,\\
0 & \text{otherwise}.
\end{cases}
$$

At most one constraint can bind strictly. For example, if $P>r$, separating detections from the rest already costs at least the Bernoulli divergence shown. Match that bound by putting detection mass at $r$ and dividing the remaining mass proportionally between limits and blanks. The conditional depth term is unchanged. A known number of opportunities can therefore supply information beyond depths alone even under extensive uncertainty about reporting rates.

The [72 constraint checks](caps.csv) are an exploratory numerical follow-up. In the full broad survey the two flexible minima agree at displayed precision. Yet at the fitted `flexible` shifts there are 24, 17 and 18 active limit constraints with summed costs of about $2.94\times10^{-66}$, $9.43\times10^{-83}$ and $4.29\times10^{-81}$ nats. These terms vanish when added to much larger values in ordinary precision. They are **costs at the saved shifts**. By themselves they do not establish a difference between optima. See the [separate calculation](#which-minima-are-unique) below.

### A counterexample if retention depends on depth

Take unit noise, log cutoff zero, and one site with competing log means $-0.5$ and $1.5$. Under the first, retain a quarter of the detections independently of depth. Under the second retain a detection at log depth $y\ge0$ with probability $\exp(1-2y)/4$. This is at most $e/4<1$. The saved densities are identical since

$$
\tfrac14\phi(y+0.5)=\tfrac14 e^{1-2y}\phi(y-1.5).
$$

Omit all non-detections. Then the blank probabilities match too. Add a second station where the two means already coincide with identical recording. The contrasts in means differ across the two sites, so a common shift alone cannot match both. The recording rule **can** make both observed laws identical. Evidence about which measurements were kept matters even when their reported thicknesses are exact.

## How we checked the scale adjustment

The profile in this study minimizes an expected loss $F(h)$ over the standardized shift $h$ in the rival's log thickness. Two facts make a global check practical.

1. **The range of candidate shifts is finite.** Each station has a matching shift $(m-n)/\sigma$. Its status probabilities are affine in the rival detection probability, which increases with $h$. Status divergence is convex in that probability and minimized at the true value. The capped version decreases up to a feasible interval and increases after it by the Bernoulli formula. For the conditional depth term, weighting a normal density by a common reporting function and normalizing gives a one-parameter exponential family. The derivative of divergence with respect to the standardized rival mean is the rival conditional mean minus the true one in standardized units. Its derivative is the rival conditional variance. The term thus decreases toward the matching shift from the left and increases on the right. These arguments also apply to a mixture of independently drawn site cutoffs and to weighted known-cutoff experiments. The sum attains its minimum between the smallest and largest matching shifts.
2. **A bound on curvature suffices.** For any fixed reporting rule, differentiating the log likelihood of a status or a measured value twice gives the conditional variance of the latent standardized reading under the rival given that report, minus one. Hence the negative expected log likelihood has second derivative at most one per station. This also holds for the conditional-depth-only experiments here because an upper-truncated or lower-truncated normal at a single cutoff has variance at most one. For instance, for a standard normal above $z$, write $L=\phi(z)/\Phi(-z)$. Its variance is $1+L(z-L)$ with $L>z$. Taking the infimum over allowed rival reporting rules preserves concavity after subtracting $Nh^2/2$ for $N$ stations. Thus on any interval $[a,b]$ a lower bound is $\min(F(a),F(b))-N(b-a)^2/8$. This follows by taking the chord of the concave function and adding the quadratic back.

Derivative bisection supplies one candidate. We split the intervals with the lowest remaining bounds until the candidate value is within $5\times10^{-11}$ nats of the smallest lower bound, before floating-point error. This controls the value, without asserting a unique shift.

The [two-station control](../../../../../../benchmarks/wrapped_angular/volume_effort.py) is important. Use unit noise, log cutoff zero, $A=.001$, $B=.5$ and pairs of means $(2.5,2.5)$ and $(0,-5)$. The derivative signs at 0, 1, 4 and 5 are −, +, − and +. A derivative bisection starting at the midpoint 2.5 discards the better minimum near 4.8566. It finds a loss about 0.13818 instead of 0.08795 nats. The global check recovers the better value. Losing limits more often than detections can also create multiple minima.

### Which minima are unique?

A separate review after the study gives a sufficient test for these particular 270 rows. Let $N$ count stations, $T$ sum the true probabilities of a saved depth and $k=\phi(1)<0.242$. Integrating the **unnormalized** normal densities for exact readings contributes $T$ to curvature. For a rival blank probability $W$ with true mass $U$ the contribution is $U\{(W'/W)^2-W''/W\}$. A nonzero multiple of a single normal tail is log concave. Such terms from blanks or limits therefore have nonnegative curvature.

* For `sparse` and `missed`, $W\ge1/2$ and $W''\le k/2$, since $|z|\phi(z)\le k$. Thus $F''\ge T-k(N-T)$. This holds for `some` too, where $W\ge1/2$, $W''\le k/4$ and total blank mass is at most $N-T$. For `outer`, some sites have complete effort and the rest meet the same bound. In all four experiments $T/N>0.2002$, giving positive curvature even on the least informative subset.
* For `hidden` the rival blank probability is $(\Phi(y)+\Phi(y-c))/2$, with $y$ the larger standardized cutoff and $c=\log(4)/0.4$. If $y\ge0$, $W\ge1/4$ and only one term in $W''$ can be positive. Hence $W''/W\le2k$. For $y<0$, let $w$ be the fraction of $W$ supplied by the smaller tail. The second derivative of $\log W$ is the weighted average of the two log curvatures plus $w(1-w)$ times the squared difference of their log slopes. The slopes differ by at most $c$ by the truncated variance identity above. Log concavity gives $w\le\Phi(y-c)/\Phi(y)\le2\Phi(-c)$, so the positive term is below $0.007$. In either region $F''\ge T-2k(N-T)>0$ since $T/N>0.422$.
* For `marks` and `halfmarks` the weighted conditional variances are positive. For `flexible0` and `flexible` add the one-sided status costs to these terms. Each positive branch is convex by log concavity of both Gaussian tails, and joins its flat segment at zero slope. The other experiments have $T>0$ and only single-tail or constant masses in each known-cutoff term.

The ratios can be checked with `expected` in [the survey table](surveys.csv) and $N=72,24,96$ for the three masks. These bounds establish a unique rival shift for these profiles. They say nothing about uniqueness of the reporting rates. The global subdivision check stays in place because other plausible parameters give the counterexample above.

There is also a way to compare the two flexible optima **without subtracting nearly equal totals**. Write $F_1=F_0+L$, where $F_0$ is `flexible0` and $L$ is the sum of the active limit costs. $L$ is nondecreasing. For the two minimizing shifts $h_0,h_1$, minimality gives

$$
L(h_1)\le\min F_1-\min F_0\le L(h_0).
$$

The [precision check](../../../../../../benchmarks/wrapped_angular/volume_effort_direct.py) evaluates both derivatives $10^{-14}$ noise standard deviations to either side of each full broad `flexible` solution. Both derivatives are negative on the left and positive on the right. At the two endpoints, $L$ agrees to at least eight significant figures with the individual costs reported above. This supplies numerical evidence of a positive difference on that tiny scale. An independent series calculation agrees. Neither calculation uses rigorous interval arithmetic. The differences remain unresolved under the study's $10^{-7}$ nats criterion.

## Replay

The [design](PLAN.md) was preserved and its remote revision verified before computing these new station scores. The [input](../fields.csv), [binary64 receipt](../receipt.json) and [parent design](../information/PLAN.md) are shared with earlier development work. From the repository root run

~~~sh
python -IS benchmarks/wrapped_angular/volume_effort.py --controls
python -IS benchmarks/wrapped_angular/volume_effort.py
python -IS benchmarks/wrapped_angular/volume_effort_figure.py
python -m benchmarks.wrapped_angular.volume_effort_direct --order 192
python -m pytest -q tests/test_volume_effort.py tests/test_volume_detection.py tests/test_volume_detection_archive.py
~~~

* The first two commands use standard Python. The first runs manufactured controls alone. The second also checks fixed and profiled losses, decompositions, previously computed known-effort values and the tables. It took about eight seconds on one CPU. Use `--out NEW_DIRECTORY` to write a fresh copy. [The figure command](../../../../../../benchmarks/wrapped_angular/volume_effort_figure.py) checks the SVG from 24 entries in the table. The last two commands use [the scientific environment](../../../../../../requirements-tested.txt).
* [Surveys](surveys.csv) has 270 rows. `expected` is the true expected number of saved depths. `fixed` and `minimum` use the original and best rival amplitudes. `h` is the optimizing shift in noise standard deviations. Multiply it by 0.4 to obtain a natural log multiplier. Each score splits into status and depth at the **same** shift. `derivative` and `optimization_gap` diagnose the numerical search. [Gains](gains.csv) has 90 rows and [signed gaps](gaps.csv) has 360 rows. Every layout comparison clears the prescribed $10^{-7}$ nats tolerance. The nearest gap in either column is $1.58\times10^{-5}$ nats.
* The [independent integration](../../../../../../benchmarks/wrapped_angular/volume_effort_direct.py) compares the atoms and numerical integral of the conditional depth contribution at both shifts. It splits the retained density at every possible cutoff, solves the constrained probabilities by a common multiplier and checks the minima by a mesh and bounded local refinement. For orders 128, 160 and 192, all 34,560 station comparisons per order agreed within $9\times10^{-14}$ nats and all totals and 270 minima within $8\times10^{-13}$. The mesh by itself cannot establish global optimality.
* A separate reader with only the design and signed inputs independently computed the 270 comparisons. Both sets of fixed and profiled totals agreed within $2\times10^{-15}$ nats. In a supplementary synthetic projection check a general constrained solver reported an inaccurate boundary result. Explicit feasible probabilities, the multiplier calculation and a supporting inequality settled the discrepancy. The study scores do not depend on that solver. Another reader supplied the two-minimum example before the plan. A third derived the free-effort bound independently. These checks share the reporting assumptions.
* A manufactured test initially expected symmetry on reversing the truth for event probabilities $1/2$ and $\Phi(-1)$. Directed divergence is asymmetric there. The [corrected tests](../../../../../../tests/test_volume_effort.py) also include a complementary pair where the two values agree. A separate stress at 13 standard deviations exposed division by a rounded zero complement in an initial projection. Computing the other tail directly corrected it. The exploratory precision check separates the two nonnegative contributions $p\log(p/q)+q-p$ and its complement for a Bernoulli divergence. With 170-digit decimal arithmetic and a normal tail continued fraction, the 72 saved constraint rows agreed within $2\times10^{-11}$ relative error on positive costs. An additional review found that two large probabilities can **both** round to one when their small complements matter. The calculation now checks both tails directly. The projection control also computes each remaining share separately to preserve a positive blank probability smaller than machine precision relative to one. For a further stress 38 standard deviations into the tail, an intermediate probability ratio overflowed even though the gradient was finite. The calculation now forms density-to-tail ratios first. Very small subnormal probabilities have limited relative precision. The code rejects tails below $10^{-316}$ and these extrapolations are outside the study. These refinements changed no survey ordering. A further critical review repeated the whole minimization and the signed gaps. It also corrected the rounded upper end of the threshold loss above from 9.2% to 9.1%.

## Next test

The drawback of `flexible` is its freedom to assign independent reporting rates to every site. A single crew might apply one protocol to many stations, or visit an entire sector or none of it. Obtain route logs, contemporaneous threshold records, maps of completed searches and the original notebook including negative results. Check how retention varies with depth. A useful synthetic follow-up would give one unknown visit probability to each route, then compare it with a **shared visit event** on the entire route. Equal marginal chances can have different joint likelihoods. A single lost cutoff label shared across sites also needs a joint calculation. The per-site optimization range above has no automatic extension to that setting.

This work changes no field record, fit, prior or survey recommendation.
