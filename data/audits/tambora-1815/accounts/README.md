# How much does each Tambora depth report change the reconstruction?

On a common background survey, **removing the foot and Batavia estimates always reduced the integral**. Neither masked an increase caused by the other. Together they changed it by 1.17–1.50%. In contrast, changing the disputed Bima account could add over 8%. A small whole-Earth effect can coexist with a large local one.

[Design](PLAN.md) · [Design and driver before new results](https://github.com/siyulai21/tephra-fallout-isopachs/commit/94e17244a8ac4e37d870dabc3dba72c4dbcb5e9b) · [Historical readings](../../../sources/tambora-1815/historical.csv) · [Supplied lines](../supplied-crosswalk.csv) · [Earlier experiment](../legacy/README.md)

## What changed?

Each entry is the integral in km³ of the **pointwise median thickness** over Earth, conditional on the earlier model and these choices. The columns show which of two proxies are included. F is 120 cm assigned at the foot of Tambora (supplied line 2). J is 0.25 cm at Batavia, now Jakarta (line 19). The backgrounds take the two compiled coordinate substitutions and omit four weak dust reports and both synthetic entries, as in `factorial-07`. Source identification and bed completeness remain disputed, especially offshore.

| Bima, line 4 | F and J | F only | J only | Neither |
|---|---:|---:|---:|---:|
| Compiled 10 cm | 113.158 | 112.972 | 111.584 | 111.481 |
| Letter, 3¾ English inches = 9.525 cm | 112.892 | 112.702 | 111.302 | 111.194 |
| Later 1½ Fuss, nominal 45 cm | 122.296 | 121.909 | 121.205 | 120.867 |
| Omitted | 122.676 | 122.258 | 121.205 | 120.848 |

See [all fits](profiles.csv), [paired changes](effects.csv) and [both orders of omission](orders.csv). F1 and J1 indicate retention. Each paired percentage uses its own starting survey as denominator.

- **Local effect.** Removing F reduced the integral by 0.85–1.41% and the predicted vent median by 26.8–33.5%. The 10 cm, J-retained fit falls from 90.53 to 60.34 cm at the vent. There is no observation at the vent.
- **Extent of support.** Removing J reduced the integral by 0.09–0.34%. The outermost radius shrank from 1,248.51 to 530.10 km in the model coordinates. The fraction beyond the last site rose from 6.16–6.76% to 24.18–26.16%. These fractions refer to **different boundaries**. They cannot measure a change of deposit in a fixed annulus.
- **Order.** For each Bima choice, every absolute F effect exceeded both corresponding absolute J effects on the log scale. The interaction, log of the joint-removal ratio minus both separate log effects from F1-J1, is positive (0.000376–0.000719). Each omission has a slightly smaller effect after the other. The two mean contributions in `orders.csv` average the log effects over both orders and sum to the joint log change.
- **Textual alternatives.** Using the letter instead of 10 cm lowered the result by 0.235–0.257%. This rounding effect exceeds removal of J on the absolute log scale for the compiled and letter backgrounds. The ranking reverses for the later and omitted readings. Using the later report raised the integral by 7.91–8.62%, omitting Bima by 8.22–8.62%. No individual planned change or joint F and J removal crossed the 10% flag under either integration rule.

The Batavia prose compares the depth to a knife. Its map symbol lacks a reliable conversion. The foot estimate has no fixed bearing, and Bima could represent different places or accumulation periods. The 30 cm foot is a scenario. Do not combine the Bima accounts, convert qualitative dust to a positive point or accept a proxy because it barely changes one integral. Distinguish [the original accounts and station evidence](../README.md) from these sensitivity tests. This exploratory comparison neither revises a survey nor estimates a posterior probability for a historical interpretation.

## Checks and resumption

Rebuild the tables with the standard library from the repository root.

```sh
python -S -m benchmarks.wrapped_angular.tambora_account_review
```

The [verification code](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_account_review.py) reconstructs the evidence fingerprints, checks [accounts.json](accounts.json) against 14 new checkpoints and two [earlier profiles](../legacy/surveys.csv), and verifies every comparison. [Tests](../../../../tests/test_tambora_accounts.py) also check the arithmetic independently. All posterior and integration checks passed. All fits assign 99.24–99.53% of the local scale weight to 192 km. The largest relative change between the 72- and 144-bearing rules was less than 2.4 × 10⁻⁷. These are numerical checks, with no guarantee of geological accuracy or predictive calibration.

For a **cache-only replay** in the [reference environment](../../../../requirements-tested.txt), use the [driver](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/benchmarks/wrapped_angular/tambora_accounts.py) at the linked revision. Keep the [legacy checkpoints](../legacy/README.md#model-and-replay) in place.

```sh
a=data/audits/tambora-1815
w=$(mktemp -d)
cp -R "$a/accounts/checkpoints" "$w/"
python -m benchmarks.wrapped_angular.tambora_accounts --output "$w" --legacy "$a/legacy/checkpoints" --limit 0
cmp "$w/accounts.json" "$a/accounts/accounts.json"
```

A cache miss with `--limit 0` stops before a new fit. Check for a complete matching file. To refit, start with a different empty output directory and use `--limit 1` for one new fit per invocation. Use that same directory to resume. Fourteen successful new fits complete the design. Preserve changed inputs, versions and any different results separately.
