# Independent arithmetic check on all 288 annular cases

All **520 final certificates** passed a second, solver-free check. This confirms the reported implications of the decimal inputs and chosen class of thinning laws in the [original comparison](../README.md). It gives additional evidence against an arithmetic or grid error as an explanation of the seven compatible cases whose entire volume range falls below the generating total.

| Claim | Complete rate interval verified | Feasible example verified |
|---|---:|---:|
| Lower volume bound | 232 of 232 | 232 of 232 |
| Upper volume bound | 232 of 232 | 232 of 232 |
| No compatible thinning law | 56 of 56 | Inapplicable |

The [audit plan](../TANGENTS.md) was registered after the initial results and before this calculation at commit [c4e1927c](https://github.com/siyulai21/tephra-fallout-isopachs/tree/c4e1927cf57003391c2fd87ccbfb5bed00517406). The [second implementation](../../../../../../benchmarks/wrapped_angular/calibration_tangent.py) parses the final witness strings as rational numbers and encloses exponential and circular constants with integers. Convex tangents and concave chords give a lower bound on every signed inequality over each rate segment. The original calculation used decimal intervals and a bound on second derivatives. The two approaches share the same physical assumptions, finite witnesses and mathematical implications. The check cannot independently validate those assumptions, the original choice of pulses or the availability of adequate field observations.

The calculation tested 73,670 segments. The 37,095 accepted leaves form complete partitions with no unresolved gaps. The largest tree required 507 tested segments, and no tree reached more than 20 bisections in depth. The [witness ledger](witnesses.csv) retains each exact signed objective, the minimum lower bound in units of $2^{-320}$ and a SHA-256 digest of the accepted leaf intervals in order. The [case ledger](claims.csv) also checks the numerical tolerances, ratios and classifications of the known analytical totals. The [receipt](receipt.json) identifies the inputs and both scripts.

## Offline checks

Run from the repository root using Python 3.12. No third-party packages or field data are required. The first command evaluates one archived condition. The second recomputes every certificate and compares both ledgers and the receipt byte for byte.

~~~sh
python -S -m benchmarks.wrapped_angular.calibration_tangent_report \
  --case diffuse-191411-6-0.05-300
python -S -m benchmarks.wrapped_angular.calibration_tangent_report --verify
~~~

A separate [resumable run](../../../../../../benchmarks/wrapped_angular/calibration_tangent_report.py) writes a local record for every condition, then assembles the ledgers. A full verification ignores these intermediates.

~~~sh
work=results/calibration/tangent-replay
python -S -m benchmarks.wrapped_angular.calibration_tangent_report \
  --work "$work/checks" --output "$work/ledgers"
python -S -m benchmarks.wrapped_angular.calibration_tangent_report \
  --output "$work/ledgers" --verify
~~~

The seven [manufactured controls](../../../../../../tests/test_calibration_tangent.py) include a dual condition that holds at both endpoints and fails inside. The archive validates every final witness without retuning the optimizer or selecting alternative coefficients. This is a numerical check with explicit arithmetic enclosures. A formal verification of the program remains open.
