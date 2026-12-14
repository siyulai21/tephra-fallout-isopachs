# Can a held-out Calbuco thickness influence which stations train a model?

14 December 2026 UTC. Register before numerical mask or perturbation comparisons. This is an audit of the conditioning of historical validation. It estimates no forecast accuracy. [Source fingerprints](sources.json)

## Exposure and source scope

We have read the principal Calbuco audit and sensitivities, the two original station feeds, the S3 inconsistencies, the related [Mingari et al. paper](https://doi.org/10.5194/gmd-16-3459-2023) and [supplement](https://doi.org/10.5194/gmd-16-3459-2023-supplement), and both Mingari code releases. We know the code exclusions, split rule and full-data clustering. No historical masks, forecast fields or changed-split counts are required to choose the test. No protected tests are reused.

Credit Leonardo Mingari, Antonio Costa, Giovanni Macedonio and Arnau Folch, [v1.0](https://doi.org/10.5281/zenodo.7259531) and [v2.0](https://doi.org/10.5281/zenodo.7877915) of [gmd-2022-246](https://doi.org/10.5281/zenodo.7259530), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Retain the original v1 feed archive at [479240bc](https://github.com/siyulai21/tephra-fallout-isopachs/tree/479240bc6a9e87ee67720184470edac6363d5cc6/data/sources/calbuco-2015). Check v2 externally by its file digest and selected member digests. Read only the approved files. Do not import, execute or publish any v2 code, map or archive. Use the identical v1 station bytes for the independent calculations. No grain or isopach symbols, new station corrections or BGS substitutions enter these tests.

Distinguish the releases. v1 `POST_DATA/clustering.py` checks a key after a loop. The 208-row `deposit.csv` still carries the two nominal values in that branch. v2 `DATA/clustering.py` lines 46–81 combines the Van Eaton and Reckziegel feeds, takes arithmetic midpoints and removes Cz.18, CAL002, Cz.n.a.2 as ambiguous and C22 as repeated. Check 160 + 44 = 204 remaining records, the C22/C11 coordinate and amount identity, all original units and station keys. Preserve the full exclusion list even where subsequent evidence changes a likely interpretation. v2 clustering sorts records by cluster before saving positions, thickness and cluster. Its provisional source labels do not define the later validation sets.

## Selection rule

Study the mathematical rule implied by v2 `config.ini`, `DATA/metrics.py`, `DATA/clustering.py` and `DATA/errors.py`. This avoids dependence on unspecified fitted cluster labels, sorting order and legacy dataframe mutation semantics. Use original midpoint $y_i$ in cm and $x_i=\max(0.1,y_i)$ **for the affinity**. For positions on a sphere of radius 6,371 km take their great-circle distance $H_{ij}$ in km. Reproduce equation S1 using the base-10 log and floor in the released code,

$$
A_{ij}=\exp\{-\tfrac12 [(H_{ij}/75)^2+(\log_{10} x_i-\log_{10} x_j)^2]\}.
$$

Hold the 204 locations and all other measurements fixed. The control omits the second squared term. In each scheme, starting from all records, remove the row with the smallest of the remaining off-diagonal row maxima. Ties can use the first row in any fixed ordering. Removed records are assigned to assimilation, the rest to validation. The code uses a score of 1 for removed rows. Require off-diagonal values below 1 by more than the wider tolerance. The 19 tested percentages $p=5,10,\ldots,95$ use $k=\lfloor 204p/100\rfloor$ assimilation rows. Check agreement with `int(percentAss*0.01*nobs)`. At 100% everyone is used and there is no validation set.

### Eliminate the unknown order

For symmetric $A$, let $m_i=\max_{j\ne i}A_{ij}$ **before** any removal. For any strict threshold separating two groups by $m_i$, every upper group's attaining edge joins two upper-group rows. Indeed both row maxima must be at least that edge value. Hence no upper-group maximum can fall while only lower-group rows are removed. All lower-group scores can only decrease. This proves that every removal sequence respects the strict order of the initial $m_i$. Internal ties can have restricted orders. We bound them without assuming every ordering is possible.

A response-independent test can condition on known station locations. The v2 rule uses additional thickness information. Changing a single row's value can affect other rows' initial maximum scores as well as its own. Fixing the identities of test stations alone cannot in general repair the effect.

For each $\epsilon\in\{10^{-12},10^{-9}\}$ allow a symmetric error at most $\epsilon$ on each affinity. The maximum has the same error limit. Define
$$
L_i=1+\#\{j\ne i:m_j<m_i-2\epsilon\},\qquad
U_i=1+\#\{j\ne i:m_j\le m_i+2\epsilon\}.
$$
All possible ranks are in $[L_i,U_i]$. Mark $U_i\le k$ as forced assimilation, $L_i>k$ as forced validation and everything else open. Use the wider allowance for decisions and preserve both. These are sensitivity bands, without an asserted machine-error theorem. With fixed size $k$, if $a,b$ rows respectively are forced to change from assimilation to validation and the reverse, at least $2\max(a,b)$ memberships change. If $u,v$ rows respectively are forced to stay in assimilation and validation, at most $2\min(k-u,204-k-v)$ change. Require all count intervals to be nonempty. They are outer bounds and need not be sharp.

## Numerical investigation

**Primary.** At 50% ($k=102$), can halving or doubling the midpoint of one station **guaranteed to stay in validation** change the assimilation set? Test every station, one at a time. Apply the floor after the perturbation. Declare a witness when either factor leaves that row forced into validation before and after the change yet forces at least one other membership to switch. Give every witness, the exclusion and mask counts, and the lower and upper number of changes. If no such case is certified, report the limited comparison as unresolved. This conditional test holds locations fixed and draws no inference about unobserved values, physically plausible shifts or the size or direction of accuracy bias.

**Secondary.** Repeat at every listed percentage. Also set a single midpoint to 0.1 or 58 cm, separately, as fixed broader sensitivity cases. Keep unchanged values and zeros in the roster. Count forced validation-to-assimilation changes of the perturbed row separately from witnesses retaining a validation target. Compare the prescribed v2 split with the position-only control, giving minimum and maximum membership changes and uncertain rows. Distinguish unique stations from perturbations and percentages. Do not treat nested masks as independent replicates. Use no alternate parameter calibration or forecast reruns.

**Controls.** Reconstruct distances from normalized Cartesian unit vectors and atan2 of cross-product norm versus dot product, repeating the main affinity via scalar Haversine and direct log ratios. Check the two formulas on all original edges and incident edges of every perturbation, retaining maximum differences. Require agreement to $10^{-12}$ on affinities. Check count bounds under both tolerances and their nesting. Verify initial-score rankings against direct greedy removal on the unabbreviated v2, position-only and all primary witness matrices, using original and reversed row order. For both original matrices also use 16 PCG64 permutations from seed 7259531. For the direct checks neither remove already assigned rows again nor include diagonal elements. Stop on violated rank or mask bounds. Test synthetic equal and unequal nearest neighbors, a minimum that changes during a tie, a nonunique cutoff, a response at the floor and a duplicate coordinate with unit affinity. On the duplicate case show whether masking and the released unit-sentinel rule can differ, then reject it for rank certification. For the other checks require agreement between the unit sentinel and explicit removal of assigned indices. Expose failures separately from an absence of a witness.

## A second route for dependence

v2 `DATA/errors.py` computes cluster means, sample standard deviations, lower error floors and relative errors across the full 204 rows before assigning the split. For any one fixed clustering with $B\le9$ nonempty clusters, the same score matrix and a fixed tie ordering produce 19 distinct nonempty proper nested assimilation prefixes. At most $B-1$ of those prefixes can be unions of whole clusters. Each such prefix must increase the number of complete clusters represented and cannot include all $B$. Thus **at least 11 prefixes split a cluster**. One cluster can split repeatedly. This claim needs the whole clustering fixed across percentages, as in a single call of the reported preprocessing scheme.

If positive cluster mean $\mu$ and absolute reading error $s>0$ lead to a relative error $s/\mu$, a change in one held-out response that changes the fixed-cluster mean cannot keep both $s$ and $s/\mu$ unchanged. Report the possibility of zero means, the numerical floor, and that changes in assigned clusters require a different calculation. Inspect which columns the source methods and metric code consume. Demonstrate the two routes separately using a manufactured example with positive mixed-cluster means and fixed cluster labels. The combinatorial statement concerns input construction. It supplies no particular effect on forecasts and does not claim that an independent test was the authors' target.

Preserve code, inputs, checksums and compact tables so another session can check each claim. Separate deterministic implications of the released mathematics from any attempt to reconstruct an author's historical execution, language environment, forecasts or scientific conclusions.
