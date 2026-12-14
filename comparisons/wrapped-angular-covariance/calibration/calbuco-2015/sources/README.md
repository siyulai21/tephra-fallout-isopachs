# Original Calbuco measurements and preservation notes

**Contains data supplied by UKRI.** The British Geological Survey's National Geoscience Data Centre lists these data as unrestricted under the [Open Government Licence](https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/). This repository records the [source locations, exact sizes and SHA-256 checksums](manifest.json). The spreadsheets stay with the provider. Check the terms and access permitted in the current session.

[Accession 114389](https://webapps.bgs.ac.uk/services/ngdc/accessions/index.html#item114389) · [Public file list and terms](https://webservices.bgs.ac.uk/accessions/item/114389) · [Catalogue metadata](https://metadata.bgs.ac.uk/geonetwork/srv/api/records/75bfcd48-4d83-116f-e054-002128a47908/formatters/xml) · [Van Eaton et al. (2016)](https://doi.org/10.1002/2016GL068076)

| Original download | Reference within the workbook | Interpretation |
|---|---|---|
| [Calbuco Deposit Measurements, Table S3](https://webservices.bgs.ac.uk/accessions/download/114389?fileName=Calbuco%20Deposit%20Measurements%20grl54177-sup-0002-tables3.xlsx) | `Van Eaton et al. Table S3`, rows 4–166 | Locations, dates and thicknesses in cm. Preserve inequality signs. |
| [Calbuco 2015 Locations and Grain Size](https://webservices.bgs.ac.uk/accessions/download/114389?fileName=Calbuco%202015%20Locations%20and%20Grain%20Size.xlsx) | `CalbucoMapLocs`, rows 2–148 and `CalbucoMapDistalGS`, rows 2–62 | Both estimated original and preserved measurements, with headings in mm but also units within free text. Grain-size evidence alone does not give thickness. |

## Verify authorized local copies

Use an existing external directory containing unmodified copies under the short names `s3.xlsx` and `locations-grains.xlsx`. The command below does not contact the source or change the files. Set `WORKBOOKS` to that directory and use the project root as the current directory.

~~~sh
python -IS - "$WORKBOOKS" <<'PY'
import hashlib, json, sys
from pathlib import Path
folder = Path(sys.argv[1])
d = Path("comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources")
for item in json.loads((d/"manifest.json").read_text())["files"]:
    data = (folder/item["file"]).read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if len(data) != item["bytes"] or digest != item["sha256"]:
        raise SystemExit("Different edition of " + item["file"])
    print(item["file"], len(data), digest)
PY
~~~

An archive can update the catalogue page without changing either spreadsheet. Preserve new bytes and their dates separately if a file differs. Without the workbooks the source comparison can be reviewed from its reported exceptions and the archived Mingari feed. A fresh reading of Table S3 requires the authorized original.
