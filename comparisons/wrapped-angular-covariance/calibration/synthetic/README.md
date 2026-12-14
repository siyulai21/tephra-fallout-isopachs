# Four deposits with known fallout volumes

[Frozen design](../DESIGN.md) · [Survey and integration inputs](inputs.npz) · [Input hashes](../design.json) · [Reproduction guide](../RUNS.md) · [Volume and footprint recovery](RESULTS.md) · [Release checks](REPLAY.md)

**The single and diffuse deposits have similar 0.5 cm footprints but very different volumes.** The single deposit contains 24 km³. The diffuse deposit contains 50 km³, with half in a broad, thin component. Even with every station retained, 46.7–47.5% of its volume lies beyond the largest surveyed radius. Less than 0.01% of the single deposit lies that far out.

![Four synthetic thickness maps, exact radial fractions beyond each radius and the range of volume percentages outside six and eight station rings](fields.png)

All four maps show true thickness of at least 0.5 cm. Blank areas can still contain fallout. The [numerical contour calculation](resolution.csv) puts about 99.5% of the single deposit's volume and 50.4% of the diffuse deposit's volume inside the respective 0.5 cm footprints. These estimates use interpolated contours. The curves and table instead use the analytic radial distribution integrated over every bearing, including deposits thinner than 0.5 cm. The vertical bands mark the ranges of maximum survey radii across the three layouts. No fitted map or volume enters this figure.

## What changes between surveys?

Each layout places twelve stations on each of eight rings. The six-ring survey drops the outer two. That puts 47.0–47.7% of the secondary deposit beyond the survey, including its second peak. A different survey with the same 72 stations in total loses three randomly selected positions per ring. A third also keeps 72 stations, leaving a continuous 90° gap centred on the reference direction. The [registered comparisons](../DESIGN.md#matched-surveys) pair each of the two systematic omissions with random loss.

Reports depend on the scattered bed thickness at each site. A reading below 0.2 cm gives an upper limit in the inspected survey. The detection-only survey discards these reports altogether. Its size-matched control uses a random subset, which can retain upper limits. The capped survey replaces readings of at least 100 cm with a reported minimum of 100 cm. All fitted minima follow the [project convention](../../../../docs/methods/reported-minimum-fitting.md).

The survey geometry can carry information. For instance, the deliberate gap indicates a privileged direction and the size of the random control depends on how many beds were detected. The fitter receives only retained observations. Row identifiers are preserved to check training membership. The fit does not reconstruct missing sites from their numbers, or use a gap label, prescribed bearing or known total. The field families and layouts are selected stress cases. Counts across these related experiments do not estimate a frequency in real eruptions.

## Reproduce the illustration

The [plotting code](../../../../benchmarks/wrapped_angular/calibration_truth_plot.py) verifies the archived input arrays and draws the analytical fields with a common reference direction. The four 1,000 km windows serve only for display. The exact total uses the complete authalic disk. A [separate check](../../../../tests/test_calibration_truth_plot.py) computes outside fractions with the complementary incomplete gamma function.

~~~sh
mkdir -p results
python -m benchmarks.wrapped_angular.calibration_truth_plot results/fields.png
~~~

The [resolution study](../resolution/) measures error in numerical contour scores. The [two-point comparison](../identifiability/) asks how well two different thin components can be distinguished from information available in a survey.
