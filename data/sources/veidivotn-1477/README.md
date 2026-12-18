# Source records for Veiðivötn 1477 CE

[Field audit](../../audits/veidivotn-1477/README.md) · [Replay](../../../benchmarks/veidivotn.py)

## Sections

[sections.csv](sections.csv) is an adaptation of Méline Payet–Clerc, Guillaume Carazzo, William M. Moreland, Thor Thordarson, Iðunn Kara Valdimarsdóttir and Ármann Höskuldsson (2026), [Bulletin of Volcanology 88, 52](https://doi.org/10.1007/s00445-026-01966-w), [supplementary Table S.1](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-026-01966-w/MediaObjects/445_2026_1966_MOESM1_ESM.docx), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Renamed headers. Preserved the literal content of the XML cells. The last comment spans 32 through 36. Blank continuation cells have the same meaning. The table gives degrees north and signed east, distances in km and thicknesses under a cm heading.

[isopachs.csv](isopachs.csv) transcribes the cm and km² columns of Table S.3 from the same supplement, reordered by increasing thickness under the same attribution and licence. These contour areas are used only for comparison. The point at 64.118° N, 18.811° W is stated in the Fig. 1 caption.

## Additional profiles

[profiles.csv](profiles.csv) is our record of localities, reported depths, thickness constraints and decisions. West is positive in this file. Add minutes divided by 60 to the degree magnitudes before negating west longitude. Empty minute columns identify decimal degrees. The Daðastaðaleiti point represents an approximate locality. The observation tables use signed east throughout.

* **H16.** M. E. Hartley, T. Thordarson and A. de Joux (2016), [Bulletin of Volcanology 78, 28](https://doi.org/10.1007/s00445-016-1022-7), Table 2 and [individual logs](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-016-1022-7/MediaObjects/445_2016_1022_MOESM3_ESM.pdf), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Extracted V1477 records, standardized units, added assessments. Log SHA-256 `289ccd580a4c4bf1b710bcdf32bf61c874fbde8f88c404a04d8d80aaad9e23cc`. [Glass analyses](https://static-content.springer.com/esm/art%3A10.1007%2Fs00445-016-1022-7/MediaObjects/445_2016_1022_MOESM4_ESM.xls) `25278b0b6fb6acbf8822c698a0f744d67420be00c09ec4c4d0d8764a6d97ca9b`.
* **B21.** Theresa Bonatotzky (2021), [University of Iceland thesis](https://opinvisindi.is/server/api/core/bitstreams/d4ccf56b-bd49-4fd7-ad12-d137be5d31ee/content), pp. 7–11 and 15, [wetland](https://doi.org/10.1016/j.catena.2018.09.022) and [dryland](https://doi.org/10.1016/j.catena.2020.105030) profiles and paper 3. Thesis SHA-256 `7ef9a6ff09766c3551e2336ae67306d2cae31e6dd9af791fd7a3bfa103adecab`.
* **F09.** Adolf Friðriksson (ed., 2009), [FS412-03265](https://fornleif.is/is/reports/fs412/report.pdf), pp. 7–8, 22. SHA-256 `7ea1add2a6d93e11556e6e6fe2db4d07038cd1b389ce7680c00024ce9795c927`.

For B21 and F09 only site facts and our interpretations are included. Rights in the original publications remain with their holders. No source images, full publications, laboratory workbooks or Tephrabase exports travel with this edition.

## Reproduce

From the repository root run `python -m benchmarks.veidivotn`. Supply `--document PATH` to check the original S.1 supplement (SHA-256 `7265051914286900fdacdaabd994068ba31662df7fe0c94b4793d6c89d4a35be`). The default replay starts at the two CSVs. It cannot verify the independent field readings against the originals. The [receipt](../../audits/veidivotn-1477/provenance.json) identifies both levels. Use `--write` only to restore missing derived files in a separate checkout.
