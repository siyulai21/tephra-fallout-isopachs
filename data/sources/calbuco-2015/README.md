# Calbuco 2015 field sources

Mingari et al. published the training and held-out field observations for the April 2015 airfall. The original ZIP and geographic figure are both CC BY 4.0. [Study and Figure 2](https://gmd.copernicus.org/articles/16/3459/2023/) · [Published data](https://doi.org/10.5281/zenodo.7259531)

| Preserved file | SHA-256 |
|---|---|
| [Source dataset](calbuco2015.zip) | `9b271e1a114167fca6e41bac14cc088b1783913b7a22f13e092041399bc619ac` |
| [Original Figure 2 with contours credited to Romero et al.](calbuco-mingari-fig2.png) | `038d1827e8ea71ca7619789cba85cf2fb25a4f922f83508d19e2a20a75d9333b` |

See the [public locations and hashes of the two UKRI workbooks](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/sources/README.md) for Table S3 and the associated location, preservation and grain-size notes. **Contains data supplied by UKRI.** Compare [the signs and ranges](https://github.com/siyulai21/tephra-fallout-isopachs/blob/5a3f69f0288d586536c63357e11900b2c3789a7a/comparisons/wrapped-angular-covariance/calibration/calbuco-2015/README.md) before reusing any feed value as a measurement.

## Lake locations

[Native raster extracts](lakes/lake-windows.npz) and [source grids, sample windows and hashes](lakes/lake-grids.json) support [the core and pit placement audit](../../audits/calbuco-2015/WATER.md#sources-and-terms). These are portions of the 2020 and 2021 ESA WorldCover land-cover grids and Copernicus GLO-30. Keep the linked credits and redistribution terms with all derivatives.

## Field tables and cross-checks

The [source register](upstream.json) gives public locators, retrieval sizes and SHA-256 fingerprints of the copies consulted. A repository cover sheet or publisher HTML may change between visits. Article PDFs, photographs and supplements outside the archived pair above are cited at source. The CSVs below are transcriptions of the relevant factual fields. The [audit](../../audits/calbuco-2015/README.md) records conversions, disputed readings and exclusions. [SHA256SUMS](SHA256SUMS) covers these local inputs.

| File | Where to check the fields |
|---|---|
| [ZIP](calbuco2015.zip) | `calbuco2015-master/POST_DATA/grl54177.csv` and `reckziegel.csv` give the two original feeds in cm. The min and max columns change order. `deposit.csv` is a derived table of midpoints. `calbuco.inp` gives the vent. See [Mingari et al.](https://doi.org/10.5194/gmd-16-3459-2023) §3 and [Van Eaton et al.](https://doi.org/10.1002/2016GL068076) §2. |
| [Reckziegel-T1.csv](Reckziegel-T1.csv) and [Reckziegel-T2.csv](Reckziegel-T2.csv) | [Reckziegel et al.](https://doi.org/10.1016/j.jvolgeores.2016.04.033) accepted manuscript, PDF pp. 23–24. Table 1 grain-sample IDs, date and coordinates. Table 2 retains the transposed geographic headings and separate measured and modeled thickness in cm. |
| [Romero-sections.csv](Romero-sections.csv) | [Romero et al.](https://doi.org/10.1016/j.jvolgeores.2016.02.027) Table 2 components and distances, Figure 3 written section annotations and §§4.1 and 5.1. The audit builder also enumerates Figure 1 labels and the additional Figure 3 inset label KAL22. No position or thickness digitized from geometry. |
| [McNamara-T1.csv](McNamara-T1.csv) | [McNamara et al.](https://doi.org/10.1007/s00445-019-1270-4) Table 1, p. 5. S and W give degrees and decimal minutes. The thickness column gives the whole bed. A to G describe subsampling. |
| [Salgado-ports.csv](Salgado-ports.csv) | [Salgado et al.](https://doi.org/10.30909/vol.06.02.173200) Table 1, p. 177, Table 3C, p. 180, and Supplement 1. S and W give degrees, minutes and seconds. Primary ash thicknesses are in mm. |
| [Hayes-T3.csv](Hayes-T3.csv) | [Hayes et al.](https://doi.org/10.1186/s13617-019-0087-3) Table 3, community ranges in cm and attribution. Consult the article narratives too, particularly where observation dates differ. |

The field audit also uses short factual observations in the cited prose. `profile` and `reference` in the [ledger](../../audits/calbuco-2015/localities.csv) identify the original statements. Public leads for unresolved records are listed in the [search notes](../../audits/calbuco-2015/SEARCH_AND_GAPS.md).
