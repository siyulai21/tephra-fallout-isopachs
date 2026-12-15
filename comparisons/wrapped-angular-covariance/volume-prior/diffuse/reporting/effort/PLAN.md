# What information survives a missing survey record?

Design dated 15 December 2026 UTC. Baseline `bf17791564501e14a64d3cd470905ce696d5763e`. The [known-effort analysis](../information/README.md) and its published scores are in hand. In that analysis measured depths distinguished two synthetic deposits even after optimizing the overall thickness of the competitor. Can the survey designs still be ranked if the register of visits is incomplete? A blank may occur without a visit. Conversely, loss of an entry can leave **all** the original information about the deposit in the archive.

The analytic identities and a manufactured example of multiple minima from two mathematical reviews are known. The reviewers had the assumed sampling law without the station means. This plan precedes the new numerical comparison. It is a follow-up on exposed development examples. No field or independent validation result, fit, noise realization or protected experiment enters it.

## Inputs and target

Use the [previous design](../information/PLAN.md), [576 ordered synthetic log thicknesses](../fields.csv) and [binary64 receipt](../receipt.json) with these SHA-256 digests, respectively.

~~~text
abcf057b83a0a7b6762f326cd286c8564c27eda433a4100db1620ad86326f2f2
ddbc21321bb978c81c9a51d1de426a5f504f521b5d5d1be3e2bb61827b04b1ae
764ccac8b8fa551b531d5a6ab9b5c531e5f8deacf274174f3b8e8762e48685e5
~~~

Use layouts 72437, 191411, 333667. Consider both directions, smaller truth 0 and broad truth 1, separately. Compare inner 72, outer 24 and all 96 stations in order. A potential reading of log thickness in cm has independent normal error of standard deviation $\sigma=0.4$. Let $m$ be its mean under truth and $n+\sigma h$ under the rival. For each experiment evaluate the directed Kullback–Leibler divergence in nats, first at $h=0$, then minimized over **one** common rival shift for that survey. Larger values imply better discrimination in expected log likelihood. These comparisons do not give probabilities of correct selection. No priors or choice of amplitude based on a realized survey.

## Experiments

The planned frame identifies each possible station. The analyst sees a retained exact value if the reading reaches a threshold and the detection is saved. A saved non-detection gives only a limit. Otherwise the entry is blank. Let $v$ be the probability of a visit, independent of the reading. Given a visit, retention has probability $a$ for a detection and $b$ for a non-detection, independent of the depth within each type. All randomizations are independent across stations. Use a known threshold of 0.2 cm, except in the last pair.

| Name | $v$ | $a$ | $b$ | Information available |
|---|---:|---:|---:|---|
| complete | 1 | 1 | 1 | Full notebook |
| partial | 1 | 1 | 1/2 | Half the limits survive on average |
| omitted | 1 | 1 | 0 | All limits omitted, every visit certain |
| visits | 1/2 | 1 | 1 | Completed visits identifiable, including limits |
| some | 1/2 | 1 | 1/2 | Some limits retained, other blanks unresolved |
| sparse | 1/2 | 1 | 0 | Only detections retained, frame known |
| missed | 1 | 1/2 | 0 | Some detections lost, all limits omitted |
| limits | 1 | 1/2 | 1 | All limits retained, some detections lost |
| outer | 1 inside, 1/2 outside | 1 | 0 | Uncertain effort only on last two rings |
| marks | 1 | 1 | 0 | Condition on identities of detected sites |
| halfmarks | 1/2 | 1 | 0 | Same conditioning under sparse search |
| flexible | 1/2 | 1 | 1 | Rival can vary effort and retention by site |
| flexible0 | 1/2 | 1 | 0 | Same nuisance freedom after losing all limits |
| labeled | 1 | 1 | 0 | Cutoff is either 0.1 or 0.4 cm and known at every site |
| hidden | 1 | 1 | 0 | Same cutoff mixture with the label lost |

A variable threshold is an independent fair draw at each site, before the reading. Losing its label leaves a detection known to be above **its** threshold and a blank known to be below its own. It does not permit assigning every blank a 2 mm upper limit. A single latent threshold shared across stations is a different experiment.

For `marks` and `halfmarks` discard all likelihood for the identities and count. Use the conditional depth likelihood at each retained station, averaged under the true survey for this design comparison. This is the expected value of a conditional score. Minimize its expectation over one common shift, without choosing different shifts for different selected subsets. Actual conditional inference given a list of detections uses one term per observed mark, **without** inverse probability weights. The expectation for an unknown sampling frame cannot be computed from detected sites alone.

## Checks on the likelihood

Put $A=va$, $B=vb$. Write $s$ and $r$ for the true and rival probabilities of a reading above the threshold. In `hidden` average those probabilities over the possible cutoffs. The status probabilities are

$$
(As,\ B(1-s),\ 1-As-B(1-s))
$$

and similarly for $r$. For retained depths add $As$ times the divergence between their two normalized distributions. With $d=(m-n)/\sigma-h$, $z=(\log c-m)/\sigma$ at a threshold $c$, that increment is

$$
A\{ d\,\mathbb{E}_c[\phi(z)]+s d^2/2-s\log(s/r)\}.
$$

Here $\phi$ is the standard normal density. The probability of accepting a given depth is the same under both models and cancels in the density ratio. For `labeled` average separate known-threshold scores. Keep only the depth increment for `marks` and `halfmarks`.

In `flexible` and `flexible0` fix the truth as in the table. Let the rival choose its own $v,a,b$ freely in $[0,1]$ at each site. Thus its saved detection and limit probabilities can range separately over $[0,r]$ and $[0,1-r]$. Test the analytic projection. A matching pair gives zero categorical cost. When one true probability exceeds its cap, charge the Bernoulli divergence to that cap and allocate the remaining mass proportionally. Check feasibility, boundary cases and an independent constrained calculation. The conditional mark term remains. This is a bound under specified nuisance freedom. Magnitude-dependent retention may destroy even this information. Give a constructive counterexample.

Check the following implications, both fixed and after reoptimization.

* `complete`, `partial` and `omitted` are equivalent. `sparse` and `missed` are equivalent. `visits` and `halfmarks` have half the values of `complete` and `marks`, respectively.
* `visits` ≥ `some` ≥ `sparse` ≥ `halfmarks`. `complete` ≥ `limits` ≥ `missed`. `complete` ≥ `outer` ≥ `sparse`. `complete` ≥ `marks`. `labeled` ≥ `hidden`.
* `visits` ≥ `flexible` ≥ `flexible0` ≥ `halfmarks` and `sparse` ≥ `flexible0`. The loss when retaining a single indicator must be distinguished from the loss of conditioning on the sites where it is positive.
* Combined fixed losses add. Each combined minimum is at least the sum of separate minima. Evaluate each increment at the stated amplitude before drawing conclusions about contributions.

## Decision and challenge

The **primary** comparison ranks the three layouts on all 96 stations for the broad truth, by the minimized score under `complete`, `sparse` and `halfmarks`. Is every pair ordered the same way? Give signed gaps between layouts and the costs of erasing effort information. Secondary checks repeat this for the smaller truth, at fixed amplitude, in each subset, and for all other experiments. Record the gain from adding the last 24 sites and compare its ordering. Show the same-visit contrast `visits` versus `sparse` separately from halving the probability of a visit. Retain every row. Require gaps exceeding $10^{-7}$ nats to assign a sign and denominators above $10^{-7}$ for fractions. Ties and unresolved numerical differences prevent a claim of stable strict order. These three layouts cannot establish robustness on other geometries.

Use the following controls before interpreting.

1. For each station argue that its loss decreases up to its own matching shift and increases thereafter, allowing flat pieces. Bracket all minima by the extreme matching shifts. Do not assume strict convexity. Check a manufactured case with $A=.001$, $B=.5$, unit noise, zero log threshold and two pairs $(m,n)=(2.5,2.5),(0,-5)$. The reviewers found distinct local minima. Use global interval subdivision or a proof covering the entire bracket. For a Gaussian shift observed through a fixed random reporting rule, the second derivative of expected negative log likelihood is bounded **above** by one per potential reading. Derive and check the resulting chord bound, also for conditional scores and profiled nuisance parameters.
2. Check identical fields, common shifts, extremes of recording, an unknown threshold, reversed roles, a sparsely retained limit, analytic projection against explicit feasible alternatives, and the published fixed-effort answers. Test an alternative reporting process that violates an assumption.
3. For each design retain fixed and minimized losses, a minimizing shift to numerical accuracy, status and mark terms at that shift, and a bound on optimization error. Reconstruct the terms, identities, inequalities and partitions to $10^{-9}$ nats per sum, allowing for the optimization bounds. Do not round away small negative residuals. Seek a global gap below $10^{-10}$ nats before roundoff. Independently integrate the retained density and atomic terms at fixed and fitted shifts, splitting at both thresholds as needed, to $10^{-9}$ nats per sum. Cross-check the minima by a second implementation within $10^{-8}$ nats. Resolve discrepancies before any scientific interpretation.
4. Preserve a standard Python replay with the inputs above, a small synthetic test independent of these layouts and a separate numerical check. Distinguish precision of a value from identification of the optimizer. The design does not establish the visit process of any real survey or change a released fit.
