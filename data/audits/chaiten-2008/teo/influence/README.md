# Does the Lago Teo core change the field?

**The 3 cm observation changes the regional median near the lake by a few percent. The integral of the median map changes by about one part in ten thousand.** The [record audit](../README.md) prefers the 3 cm tabulation on stratigraphic grounds. The fit alone would give little reason to choose between that and the 2 cm drawing.

The [comparison plan](https://github.com/siyulai21/tephra-fallout-isopachs/blob/9098b1f11e5002f12ca412d27b7cadce8c0d9801/data/audits/chaiten-2008/teo/PLAN.md), recorded at `e565c19b33b03195e92a90142028147f7cefc508`, specifies all three fields, predictive checks, nearby sites, angular sampling and both production checks. The 329-site omission control already contains Chumildén. The two 330-site variants change only the one additional lake value. Neither includes the [reconstructed β loads](../../loads/README.md).

## Before the site entered the fit

At 72°42′22.4″W, 42°54′8.1″S the predicted regional thickness was 2.635 cm, with central 95% interval 0.734–9.298 cm. A hypothetical preserved local bed had median 2.565 cm with interval 0.632–10.121 cm. Its lower-tail probabilities were 0.360 at 2 cm and 0.590 at 3 cm. The [full predictive table](before.csv) includes both processes. There is no lake-specific calibration. These broad predictions allow either reading, redistribution within the lake, incomplete primary fallout and differences in compaction. They do not establish any particular depositional mechanism.

## Paired results

| Lake treatment | Sites | Lake median, cm | Integrated 25th / 50th / 75th percentile maps, km³ | Change in central integral |
|---|---:|---:|---:|---:|
| Omit | 329 | 2.635 | 0.271058 / 0.381222 / 0.550512 | reference |
| Graphic 2 cm | 330 | 2.502 | 0.271607 / 0.381417 / 0.549876 | +0.0512% |
| Table 3 cm | 330 | 2.732 | 0.272100 / 0.381182 / 0.548291 | −0.0104% |

These are [whole-Earth integrals of pointwise quantiles](fields.csv). Joint volume uncertainty requires spatially coherent draws and cannot be inferred from the distance between these integrals. All three numerical checks pass, including maximum relative integration refinement below 3.1 × 10⁻⁷. The refinement check addresses integration only. The signs of these tiny shifts carry little weight given other numerical and geological uncertainties.

* The [seven locations](sites.csv) include the five earlier observations within 6 km. Under the 3 cm treatment each of the five regional medians rises, by 0.94–3.84%. With 2 cm each falls, by 1.54–5.32%. A5c-327 has the largest relative response among them in both cases. The much more distant Chumildén median rises under either reading (+2.15% and +1.26% respectively).
* At the 8.7205 km lake radius the [72 bearings](angles.csv) sample a complete circle, with 5° increments measured clockwise from true north at the vent. The largest magnitude change for 3 cm is −0.279 cm at 95° and the largest proportional response is +3.67% at 210°. For 2 cm those values are +0.581 cm at 120° and −5.09% at 215°. Medians rise at 26 and 37 sampled bearings respectively. A positive local response can coexist with decreases elsewhere as the fitted distribution of shapes changes.

The [receipt](receipt.json) preserves the survey, code and result checks. Predictions at all 79 comparison locations agree with the two signed production fields to within 3.2 × 10⁻¹⁵ relative and the three map integrals agree exactly in each case. All comparisons use the historical accelerated engine specified in the plan. The full 3 cm release uses a later source revision. The comparison addresses the selected outputs only.

## Recheck or regenerate

Run the offline verification and tests from the repository root.

```bash
.venv/bin/python -m benchmarks.andes_chaiten_teo_effect --verify
.venv/bin/python -m pytest -q tests/test_andes_chaiten_teo_effect.py tests/test_andes_chaiten_lake_result.py
```

Full regeneration requires the two production packets, the current checkout with the [comparison driver](../../../../../benchmarks/andes_chaiten_teo_effect.py), and the source revisions below. The [coastal archive](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/chaiten-coast/README.md) contains just the four packet files needed from that release. Set `LAKE` to the directory containing `artifacts.json`, `report.json`, `earth-integrals.json` and `posterior.npz` from the tabulated 330-site release. The intended published location is `eruptions/chaiten-2008/results/wrapped-angular-covariance`. For a fresh production replay use the 330-site entry in the [field roster](https://github.com/siyulai21/tephra-fallout-isopachs/blob/f9da69d001011a9e3653ea4afd4e78e09833502c/docs/research/field-candidates.json) with source `6760597b19909550764943401e9cfb32dd9c3ef4`.

```bash
set -eu
root="$PWD"
py="$root/.venv/bin/python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
work=$(mktemp -d)
if test -z "${LAKE:-}"
then
    git show f9da69d0:docs/research/field-candidates.json > "$work/roster.json"
    "$py" -m benchmarks.field_candidates --roster "$work/roster.json" --case chaiten-2008 --stage "$work/source"
    git archive 6760597b19909550764943401e9cfb32dd9c3ef4 src | tar -x -C "$work/source"
    LAKE="$work/field/chaiten-2008"
    (
        cd "$work/source"
        export PYTHONPATH="$PWD:$root"
        "$py" -P -m benchmarks.field_candidates --roster "$work/roster.json" --case chaiten-2008 --preflight
        "$py" -P -m src.empirical_isopach.cli fit chaiten-2008 \
            --numerics accelerated --resume --output "$LAKE"
    )
    "$py" -m benchmarks.field_candidates --roster "$work/roster.json" --case chaiten-2008 --results "$work/field" --require-all
fi
"$py" - "$LAKE" <<'PY'
import json, sys
from pathlib import Path
r = json.loads((Path(sys.argv[1])/"report.json").read_bytes())
assert r["observations"]["sites"] == 330
assert r["input_sha256"] == "57e58470b2a8134a6576bfa9af31a7f23b58a560cae454035ecddc686d5d570b"
assert r["engine_sha256"] == "e2399f0abcd2bcd45245d4300982388064181bbe76b684daf71116da03cc3916"
PY
git archive 5570b366e13399526e18171dbd93b0278c415418 src | tar -x -C "$work"
PYTHONPATH="$work:$root" "$py" -P -m benchmarks.andes_chaiten_teo_effect \
    --coastal comparisons/wrapped-angular-covariance/chaiten-coast/principal \
    --lake "$LAKE" --cache "$work/checkpoints" --output "$work/paired"
```

The original three comparison fields cost 270 CPU seconds in total, excluding production. An interrupted run may reuse the same cache if its identities still match. Compare scientific quantities with tolerances in the plan. Storage and run metadata may differ across replays.
