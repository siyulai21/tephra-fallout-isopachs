# Chaitén with Chumildén, before Lago Teo

The 329-site field adds the estimated 2 mm retained bed at Chumildén to the [328-site reconstruction](../chaiten-west/before/). This archived intermediate survey isolates the [influence of the coastal report](../../../data/audits/chaiten-2008/west/influence/README.md). It is also the lake-omission case for [Lago Teo](../../../data/audits/chaiten-2008/teo/PLAN.md). Substituting the latest eruption catalogue entry would change the experiment.

The Earth integral of the median thickness map is **0.38122 km³**. The conditional central 95% interval from joint volume draws is 0.25879–0.89558 km³. These are distinct summaries of an asynchronous preserved deposit. A wide conditional interval still omits structural uncertainty about retention, atypical observations and poorly sampled sectors.

## Four retained files

[principal/](principal/) is a **partial copy** of the original fit. [artifacts.json](principal/artifacts.json) remains the historical manifest, including all thirteen original payload digests. Three payloads are retained here. They are [report.json](principal/report.json), [posterior.npz](principal/posterior.npz) and [earth-integrals.json](principal/earth-integrals.json). The ten remaining payloads and the separately generated thickness–area products are omitted. A full release verifier will therefore find missing files. The retained set is sufficient for the signed influence and lake comparisons. The original archive inventory is [the pre-lake file](../../../data/audits/chaiten-2008/archive-sites.json).

To verify the retained bytes, run from the repository root in a Bash shell with the project environment installed.

```bash
py="$PWD/.venv/bin/python"
packet="$PWD/comparisons/wrapped-angular-covariance/chaiten-coast/principal"
"$py" - "$packet" <<'PY'
import json
from hashlib import sha256
from pathlib import Path
import sys

folder = Path(sys.argv[1])
stamp = (folder/"artifacts.json").read_bytes()
assert sha256(stamp).hexdigest() == "6c2c68cf87b6779bfb2f8cd9c67de1e2a70d63c6e28a418a6bccdd9e0f5a45de"
checks = json.loads(stamp)["artifacts_sha256"]
assert len(checks) == 13
for key in ("posterior.npz", "report.json", "earth-integrals.json"):
    assert sha256((folder/key).read_bytes()).hexdigest() == checks[key]
PY
```

## Regenerate the complete fit

Use a checkout with both historical commits available. The model and the index came from distinct revisions. The catalogue below restores the exact original registry in an isolated directory. The current checkout supplies the [fitting](../../../data/inputs/chaiten-2008-coastal-fitting.csv) and [reported](../../../data/inputs/chaiten-2008-coastal-reported.csv) tables, [coastal provenance](../../../data/audits/chaiten-2008/west/provenance.json) and inventory. No registered edition in the working checkout changes.

```bash
set -eu
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1 MPLBACKEND=Agg
py="$PWD/.venv/bin/python"
stage=$(mktemp -d)
git archive 5570b366e13399526e18171dbd93b0278c415418 src | tar -x -C "$stage"
git archive c04e0b68a61f4b9bcf497fc9a5969c53cf20ebb2 data/datasets.json | tar -x -C "$stage"
mkdir -p "$stage/data/inputs" "$stage/data/audits/chaiten-2008/west"
cp data/inputs/chaiten-2008-coastal-fitting.csv data/inputs/chaiten-2008-coastal-reported.csv "$stage/data/inputs/"
cp data/audits/chaiten-2008/archive-sites.json "$stage/data/audits/chaiten-2008/"
cp data/audits/chaiten-2008/west/provenance.json "$stage/data/audits/chaiten-2008/west/"
"$py" - "$stage/data/datasets.json" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

path = Path(sys.argv[1])
catalogue = json.loads(path.read_text(encoding="utf8"))
catalogue["datasets"].append({
    "name": "Chaitén 2008 eruption",
    "slug": "chaiten-2008",
    "presentation": {
        "title": "Chaitén 2008 eruption",
        "age": "May 2008 onset",
        "target": "Asynchronous airfall, chiefly 1–6 May, with later ash through January 2009 including Chumildén by 2 June, plus preserved later exposures",
        "age_source": "https://doi.org/10.1007/s00445-010-0428-x"
    },
    "file": "inputs/chaiten-2008-coastal-fitting.csv",
    "reported_file": "inputs/chaiten-2008-coastal-reported.csv",
    "audit": "audits/chaiten-2008/west/provenance.json",
    "audit_case": "principal",
    "archive_evidence": "audits/chaiten-2008/archive-sites.json"
})
path.write_text(json.dumps(catalogue, indent=2, ensure_ascii=False)+"\n", encoding="utf8")
assert sha256(path.read_bytes()).hexdigest() == "2b4a838224de5ea3d11d485aeec6d60ee940c30f3fd4a85b1314231791392601"
PY
packet="$PWD/comparisons/wrapped-angular-covariance/chaiten-coast/principal"
out="$stage/fit/chaiten-2008"
(
    cd "$stage"
    PYTHONPATH="$stage" nice -n 4 "$py" -m src.empirical_isopach.cli fit chaiten-2008 \
      --numerics accelerated --resume --output "$out"
)
printf 'Reconstruction saved in %s\n' "$out"
"$py" - "$packet" "$out" <<'PY'
from hashlib import sha256
import json
from pathlib import Path
import sys

packet, out = map(Path, sys.argv[1:])
expected = json.loads((packet/"artifacts.json").read_bytes())
assert json.loads((out/"artifacts.json").read_bytes())["identity"] == expected["identity"]
for key, digest in expected["artifacts_sha256"].items():
    print(key, "match" if sha256((out/key).read_bytes()).hexdigest() == digest else "different")
PY
```

The original job used the accelerated all-site backend, automatic continuation and a fresh output directory. It selected `wrapped-angular-local-direction-v6`. On a shared worker the run took 73 min 19 s elapsed, 405.3 s user CPU and 7.4 s system CPU. The command leaves the reconstructed products and historical sources in the temporary stage. Reuse that stage and output for a restart. Inspect every reported difference. Version-dependent image rendering, compression or numerical libraries may affect byte identity. Do not overwrite a historical packet with a new run.
