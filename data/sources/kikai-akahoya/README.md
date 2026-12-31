# Kikai–Akahoya sources for Unit A and later ash

[Central Kinki ash beds](../../audits/kikai-akahoya/kinki.md) · [Field readings](../../audits/kikai-akahoya/kinki.csv)

[Field decisions](../../audits/kikai-akahoya/README.md) · [Field and input hashes](../../audits/kikai-akahoya/kagoshima-provenance.json) · [Offline replay](../../../benchmarks/kikai_airfall.py)

## Reproduction inputs

For the [KR01-09 piston cores](../../audits/kikai-akahoya/kumano.md#original-kr01-09-logs), use Kawamura et al. [2003, Tables 1–2 and §4.2](https://dl.ndl.go.jp/pid/1016480) and [2007, p. 185 and Figs. 1–2](https://doi.org/10.5575/geosoc.113.184). The [offshore occurrence table](../../audits/kikai-akahoya/offshore-occurrences.csv) records the other analytical samples and the [KR15-10 WB6 PL05 pilot core](../../audits/kikai-akahoya/kumano.md#wakasa-bay-wb6-pilot-core). Only the two KR01-09 beds at PC-3 and PC-5 supply thicknesses from this review.

The [Yanagisako and Kumano Basin audit](../../audits/kikai-akahoya/kumano.md) documents the paired excavation layers and [29 GH82-2 core observations](gh82-2.csv). The latter records printed station positions, depths, thicknesses and linked analytical sample IDs from [Nishida and Harada (1987), Tables 1–2](https://nara-edu.repo.nii.ac.jp/records/7982). The [navigation check](../../audits/kikai-akahoya/kumano.md#navigation-check) places station 70 at 33°40.9′ N, resolving a conflict with the printed 33°49.9′ N. The accompanying articles and figures remain at their source repositories.

[Hokuriku coastal cores](hokuriku.csv) record nine boreholes from [Higashino et al. (2014)](https://kanazawa-u.repo.nii.ac.jp/records/29481) and a separate [Kahoku core from Arai et al. (1992)](https://kanazawa-u.repo.nii.ac.jp/records/11589). The [audit](../../audits/kikai-akahoya/README.md#hokuriku-coastal-cores) records the contact checks, map controls and file hashes. The reported thickness field follows the table where it conflicts with the text. The amount and kind fields contain the interpreted constraint.

- Haruta, Y., Maeno, F. and Suzuki, Y. J. (2026), *Reconstruction of the plinian phase of the 7.3 ka “Akahoya” caldera-forming eruption at the Kikai caldera, Japan*, Journal of Volcanology and Geothermal Research 472, 108541. [Paper, CC BY](https://doi.org/10.1016/j.jvolgeores.2026.108541) · [Original Supplement 2](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-mmc2.xlsx) · [Workbook preserved unchanged](1-s2.0-S0377027326000144-mmc2.xlsx). The investigators provide the coordinates, dates and thicknesses. The reconciliation, decisions on ambiguous components and derived tables are this project's interpretation.
- 抜水茂樹 and 上床真 (2020), [宮脇遺跡, Miyawaki site](https://doi.org/10.24484/sitereports.72332), Kagoshima Prefectural Foundation for Cultural Promotion, Buried Cultural Properties Research Center, excavation report 28. [Full field report at the prefectural archive](https://www.jomon-no-mori.jp/wp-content/uploads/2020/04/H46001-3-0028.pdf) · [Register transcription and four layer entries](miyawaki.csv). The site register on PDF p. 7 locates the excavation. Printed p. 15 lists average thicknesses, Figs. 3–6 show the survey and sections on pp. 16–19, and 成尾英仁 describes the fall and adjacent sands on pp. 116–117. The English roles in the CSV are interpretations. The site coordinate and thickness come directly from text.
- Nishihara, A., Geshi, N. and Naruo, H. (2022), [Table S2](https://doi.org/10.3389/feart.2022.988373.s004), [workbook already archived in the repository](../sakurajima-satsuma/nishihara-2022-tables.xlsx) and [original file identity](../sakurajima-satsuma/source-files.json). Column AA describes K-Ah at Sakurajima survey sites. It checks four named exposures in Haruta's dataset and supplies no separate Unit A reading.

## Supporting material

The article landing page and SSRN delivery links did not return the full manuscript in this environment. The [indexed published abstract](https://api.openalex.org/works/https://doi.org/10.1016/j.jvolgeores.2026.108541), author supplements and publisher's figures were accessible. The abstract distinguishes A2 from the unambiguous fallout. Supplement 1 identifies Unit B as intraplinian current deposits. We read the original photographs, sections, legend and comparisons for phase and preservation evidence. No figure supplies a numeric observation or position. The publisher's images and report PDFs can be checked against these SHA-256 hashes.

| Evidence | SHA-256 |
|---|---|
| [Haruta et al., Supplement 1](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-mmc1.docx) | `0dcdadc631503fc655dd17045f7dabe3ccbf58e682ae2cd16d87a99eea3cf3cc` |
| [Fig. 3, measured sections](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr3_lrg.jpg) | `2a2c9406806836753b45407e4a72433825c500c22b49635fa420892a283fbbf5` |
| [Fig. 4a–g, proximal exposures](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr4a_lrg.jpg) | `a0822b848891768779ba57861123aebd3a785ccd12db8fa9a6b7992bad9a445c` |
| [Fig. 4h–k, A4 and distal sections](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr4b_lrg.jpg) | `4d4963d2c7f331d1b8e06f5684938fa059745c6dcace3cb773f3465e2116814e` |
| [Fig. 7, survey and legacy data legend](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr7_lrg.jpg) | `2fae094b7cec8e37256764dffd54cbeb7f41270c8e243dba3a6b1f611ed91146` |
| [Fig. 9, welded Unit B](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr9_lrg.jpg) | `3a2f81e5134442015a9ecd2a6481c0ba7cc0fa3a33b951a4bf6b4f11afa9623f` |
| [Fig. 10, erosion and contacts](https://ars.els-cdn.com/content/image/1-s2.0-S0377027326000144-gr10_lrg.jpg) | `997c5dfdcb79da03b5248aff8c06c22c6dc308afcfd4deccb4481b2b4d7869eb` |
| [Miyawaki report 28](https://www.jomon-no-mori.jp/wp-content/uploads/2020/04/H46001-3-0028.pdf) | `7fce9fa42ccc340b6221e7ecfeba2604a630a819c5a87edaf01e38342942b554` |
| [Kuwahata 2013, age review](https://www.jstage.jst.go.jp/article/jaqua/52/4/52_111/_pdf/-char/ja) | `c7ed2b3bbe3023b8f45d8fef471cce9ad6624ad93ea216768b0c48306f2e60a3` |
| [Ui 1973, stages I–IV](https://www.jstage.jst.go.jp/article/kazanc/18/3/18_KJ00003452861/_pdf/-char/ja) | `c1fa768bf19164572e75566b8614bac24bacad5075fc01896cbd3504bbeb00e5` |
| [Machida and Arai 1978, regional sections](https://www.jstage.jst.go.jp/article/jaqua1957/17/3/17_3_143/_pdf/-char/ja) | `247be2a490a0eeb312b9f8bb737186806c6dd6e5afd3eb9cc0657eadb435ff4d` |
| [Haruta and Maeno 2024, climactic ash](https://www.jstage.jst.go.jp/article/vsj/2024/0/2024_215/_pdf/-char/ja) | `94b613f2567d76ddc5b3dc44ed94677641a1e8425b9547a2bf5b9687328ba684` |
| Moriwaki et al. (2011), accepted manuscript, Fig. 2 | `4761c3f7c245328cdd8279ac3419a66b79725b60f9d2cfd48fd595f11836c19b` |
| [Ishimura et al. (2010), MK09 log and map](https://doi.org/10.5026/jgeography.119.775) | `eedb65cf8c62164c5051642f7f153ccbc9e2000ef0f9fc28cc7084716c2519fc` |
| [Takemura et al. (1994), Lake Mikata MK comparison](https://doi.org/10.5026/jgeography.103.233) | `7c9b233cfcaf6472ca59ddc897f029440790675c93614a2511a06a4064952393` |
| IODP 346, U1428 visual core descriptions | `a0aa54e1098b54bb8e57c10832361a64a1ac46023fd42c4ff697ef7d0fc23348` |
| IODP 346, U1429 visual core descriptions | `27c5a33174eb120bf1010497af1dedf00b817ee0977a24097e3b18fce05f799e` |
| Sagawa et al. (2018), supplementary tephra table | `00cf90fb237ca1618847a7b3f5e676947601dc01537111dc39f0cf2321a19012` |
| Albert et al. (2019), manuscript, Table 1 | `d4df712c31b54da1950b2bd6425ebe90767d6b40b128ac1281d6e073f8c888ce` |
| Maruyama et al. (2019), SG93 and SG06 | `d21a40dc5dd622702d780ab81da519447b418db12ead30ce10d6649f071e027b` |

The [additional K-Ah sections](../../audits/kikai-akahoya/README.md#additional-k-ah-sections) document primary references, position checks and conversions, including the Lake Mikata MK09 core. The 23 Nishihara readings come directly from column AA above.

To check the local evidence, run `python -m benchmarks.kikai_airfall --verify` at the repository root. Without the flag, the program regenerates the reported, fitting and phase files, the section, locality, alias, neighbour and comparison tables, and the archive and provenance records. The human-reviewed source transcription and narrative are retained separately.
