# Independent sign and threshold checks

Supplement suggested by a blind review after the design and scorer were frozen. No new lattice overlap score was read to select these checks. They leave the historical and signed results intact. This package uses the four existing thresholds, all shifts and all 36 conditions. It does not refit, add quadratures, change a grid choice or apply an arbitrary numerical zero rule. Any disagreement is reported alongside the primary result.

## Falsification controls

Ten true unit-weight hits, eight fixed comparator hits and seven then nine censored hits are nested. The exact two changes sum to zero. Computing the two ratios separately in binary64 and then averaging the changes can produce a nonzero sign. Compare to exact area arithmetic. A second control compares the registered perturbation XOR against the absolute-difference ledger at each cutoff, its adjacent representable numbers and both exact model boundaries. A closed interval test on the absolute distance need not equal membership changes under threshold perturbations. Definite membership includes equality at one endpoint, while a rounded threshold can admit a point barely outside the ledger. The control must identify such a disagreement and account for the inequalities.

## Scope

Run the manufactured controls first. Real comparisons require the complete 36-case inventory, the 12-file scoring digest and matching complete primary and replay score hashes passed and supplied explicitly on the command line. The checker will not import any fitting or scoring software. It reads only sealed fixed inputs, CDF values, manifests and the signed tables. Compare all unit, shape, layout and full-cohort IoU changes at shift, pair and resolution levels, covering the two old grids as well as both lattice sizes. Keep both comparators and all four thresholds. For each, report the signs of the nominal change and of both opposite-endpoint subtraction bounds. Record every sign discrepancy, the maximum absolute numerical discrepancy and every comparison with absolute nominal score at most 10⁻¹². That numerical threshold is descriptive only. Recompute the primary classification with exact signs for each alternative below.

* **Rounded cuts** keep all signed predicate masks at the actual rounded log-threshold and ±10⁻⁹ cutoffs. This isolates the effect of ratio and addition arithmetic.
* **Dyadic cuts** compare to the represented log-threshold and the input binary64 representation of 10⁻⁹, but form the displaced cut in exact arithmetic.
* **Real cuts** use a rational enclosure of log 2 from its positive atanh series, multiplied by −1, 0, 3 or 5, and exact 1/10⁹. All predictions and log truths remain the stored doubles. If the enclosure cannot establish a unique operative binary64 cutoff, the applicable claim is unresolved.

For a ≥ test, use the smallest representable argument at least as large as the ideal threshold. For a ≤ test, use the greatest argument at most that large. Check the adjacent representable arguments on both sides. A closed-boundary truth is therefore retained at equality, as is a CDF equal to 0.5. Record ledger counts and perturbation-decision XOR separately, preserving all locations with membership, ledger or cutoff sensitivity.

## Exact area arithmetic

Within a grid, align the denominators of the positive dyadic weights to a common power of two. Split the resulting integers into 32-bit limbs. A column has at most 8,192 entries below 2³², so each partial sum fits exactly in 64 bits. Reassemble using arbitrary-size integers. Directly form the signed intersection-over-union change and the two opposite sensitivity corners by integer products and differences. An equal-weight group of k such ratios has the sign of their sum. Sum individual floors and ceilings on a common 2⁻¹⁶⁰ lattice. This produces an outward interval of width at most k·2⁻¹⁶⁰ for the sum. Use exact rational addition whenever it cannot certify the strict sign, including possible ties. Equal-size pairs and uniform block counts imply this ungrouped sum and the prescribed hierarchical average agree in exact arithmetic.

These checks concern represented inputs and rounded comparisons. They cannot certify the original CDF evaluator, continuous-disk overlaps, the fitted posterior, or the effects of changing field or survey assumptions. Record any discrepancies, including true zeros, without treating them as a new primary endpoint.
