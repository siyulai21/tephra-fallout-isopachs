# Would the Enco percentile still be resolved without the best improvements?

**Yes for any three labels. Four particular labels would leave the question open.** For each removed improvement we return to its older, less informative upper bound. We retain every model component and its full weight. This is a test of how the [new bound](README.md) was established. The model and its volume distribution stay the same.

This [supplement](https://github.com/siyulai21/tephra-fallout-isopachs/commit/b9e87f543a2bc73d82a767cd07f7c0bb8dbb437c) was specified after seeing the original results, including their prefixes, and before calculating the worst reversions. The criterion is to put the probability above 10,000 km³ below 0.025 by at least $10^{-8}$ under **both** settings. The full comparison resolves that question. Testing the result again after removing an improvement does not imply that improvement was wrong.

## Worst combinations

Each cell gives the largest attainable upper bound after undoing the stated number of improvements. Round numbers are displayed to ten decimal places. All decisions have more than the additional $10^{-12}$ separation specified in [the supplement](REVERSION.md).

| Unit restored to the earlier calculation | Restored | Nominal | Adverse | Both clear the criterion |
|---|---:|---:|---:|:---:|
| None | 0 | 0.0217271540 | 0.0217271691 | yes |
| Individual label | 3 | 0.0248363508 | 0.0248363663 | yes |
| Individual label | 4 | 0.0255401595 | 0.0255401757 | no |
| Entire group | 1 | 0.0248265404 | 0.0248265561 | yes |
| Entire group | 2 | 0.0273829904 | 0.0273830071 | no |
| Same shape index across groups | 1 | 0.0245145150 | 0.0245145306 | yes |
| Same shape index across groups | 2 | 0.0264993692 | 0.0264993856 | no |

The four most influential labels in both settings are 160072, 145960, 146254 and 160366, in order. They are precisely the four combinations of groups 165 and 181 with shape indices 430 and 724. These are also the two most influential groups and two most influential shape indices. Numbers start at zero. The native index is $882g+j$. A repeated index $j$ need not imply identical physics at different scales. The two block partitions are separate tests. A single label can be in both an influential group and an influential shape class.

For each label $i$ write $c_i$ for the earlier probability ceiling and $b_i$ for the better of that ceiling and the two new methods. Its gain is $w_i(c_i-b_i)\ge0$. At fixed weights and fixed individual ceilings, returning a set to the earlier method raises the sum by exactly the sum of those gains. Sorting by gain therefore gives the worst possible loss for every subset size. The same argument holds after adding gains inside a disjoint partition. The frozen allowances are carried forward. The tiny-term reserve is below $10^{-280}$ here and cannot affect the comparison at the stated tolerance. This arithmetic is conditional on valid per-label inequalities. Neither this check nor a passing sensitivity study defends against a shared error in those inequalities.

## One command without a scientific installation

Keep the [check](../../../benchmarks/wrapped_angular/enco_reversions.py) and three files at the same edition and their original relative locations, [population.npz](population.npz), [labels.csv.gz](labels.csv.gz) and [decisions.csv](decisions.csv). Use Python 3.11 or newer at the root.

```sh
python -IS benchmarks/wrapped_angular/enco_reversions.py
```

The check requires the original SHA-256 identities. It reads fixed numeric arrays directly without NumPy, recomputes the nominal unlogged ranking of all 225,792 labels, converts the translated normal limits with `erfc`, takes the minimum of the recorded projection directions, reconstructs the untouched and updated contributions and tests both thresholds. The [tests](../../../tests/test_enco_reversions.py) compare the sorting argument with enumeration and check ties, overlapping index classes and the threshold guard.

The first 17 selected labels in the original priority order suffice for translation or the combined method. Projection alone needs 21 in that order. These are retrospective facts about **prefixes**, distinct from the worst losses in the table. The full study used 4,096 labels. No smaller experiment has been substituted for it.
