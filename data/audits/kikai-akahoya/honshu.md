# Kikai–Akahoya in two central Honshu cores

**Two thin beds add distal evidence to the [phase register](../../inputs/kikai-akahoya-phases.csv).** These are discrete ash layers within longer sediment sequences. Each has one complete local section and one complete bed measurement. Both authors identify K-Ah, but neither resolves an opening package or a unique later phase. Keep `undifferentiated_distal` and `PhaseAttribution=unknown`. The [joint fit](../../../eruptions/kikai-akahoya/README.md) uses the new evidence. The 189 opening-fall constraints and their primary fit remain unchanged.

| Section | Ash thickness | Direct evidence and position |
|---|---|---|
| KA-NJ88 | 0.2 cm | [Kumon, Kawai & Inouchi (2003), pp. 14–15, Fig. 2](https://doi.org/10.4116/jaqua.42.13). Lake Nojiri NJ88, BW387 at 387–387.2 cm. The 28.9 m water-depth station is at 36°49′35″ N, 138°12′59″ E. Assume historical Tokyo datum as in the [NJ88 audit](../aira-osumi/joetsu.md), giving 36.8294562° N, 138.2132419° E. Allow about 0.5 km for datum uncertainty. |
| KA-NKM-1 | 0.1 cm | [Miyamoto, Yasuda & Kitagawa (1995), pp. 866, 869–870 and Table 1](https://doi.org/10.5026/jgeography.104.6_865). Naka-ikemi Moor NKM-1 has **1 mm** of light brown ash within 528–529 cm. Use the stated bed thickness. The 1 cm sampling interval includes sediment. Platy bubble-wall glass has refractive index 1.5071–1.5135. The [moor location, p. 62](https://doi.org/10.34596/hisbot.12.2_61), 35°39′50″ N, 136°05′10″ E, is a proxy with about 1–2 km uncertainty. |

The nearest existing Kikai sections are about 54 km and 20 km away respectively. Within NJ88, AT at 1021 cm and dispersed Aso-4 at 3893 cm are deeper events. Likewise NKM-2 is a separate 10 cm AT bed at 17.56–17.67 m. No depths, host intervals or other eruptions enter either K-Ah thickness. Aquatic redistribution may affect preservation even where the entire visible layer is logged. The [WB6 patch](kumano.md#wakasa-bay-wb6-pilot-core) remains occurrence evidence without a primary thickness constraint.

[Input hashes and article checksums](honshu-provenance.json) · [Earlier offshore audit](kumano.md) · [Opening-fall observations](../../inputs/kikai-akahoya-kagoshima-reported.csv)

The joint volume rises from 156.35 to 156.94 km³. The primary opening-fall estimate remains 5.106 km³ with geographic loss 0.735.

## Reproducing both maps

A fresh Steered Phase Shapes run on the registered survey reproduced all 17 [primary files](../../../eruptions/kikai-akahoya/results/steered-phase-shapes/README.md) byte for byte, including the three-scale map, grid, volumes and predictions. The 189 Unit A observations give 5.10577 km³, with geographic and outer-band log losses of 0.735 and 0.454. The two new undivided beds cannot be assigned to Unit A.

The [joint run](../../../eruptions/kikai-akahoya/README.md) reads all 422 phase rows. The measured-section block error rises from 0.918 (77 of 77) to 1.027 (79 of 79). Outer-quarter error falls from 6.482 (51 of 51) to 6.379 (53 of 53). Both errors are mean absolute log distances. The very large distal error limits confidence in extrapolating to thin beds.

Use an empty output directory for the first command. The comparison ignores the runtime lock.

```sh
tephra-isopachs fit kikai-akahoya --model steered-phase-shapes --output results/kikai-honshu-review
diff -qr --exclude='*.lock' results/kikai-honshu-review eruptions/kikai-akahoya/results/steered-phase-shapes
python -m scripts.publish_phases kikai-akahoya
python -m scripts.publish_catalogue --verify
python -m scripts.build_catalogue --verify
```

| Checked file | SHA-256 |
|---|---|
| Unit A fitting table | `75233c1283bbec9248411ab2e8c8cb049dff38469c478210bff7dfe837c1a66f` |
| Primary artifacts.json | `622722dbfe5f880fab5ed71ce510327226a737175470d9f5c1f08380349aeeff` |
| Original primary map image | `af6af8c739483ff4f1ecd3c89b8351a55c54b72c2da80dbc9ef4689950d163a7` |
| Updated phase table | `1153c6729a62398309f9ad2e2ed43f0195f3c65442a3a2c51fd7541e9f04e69a` |
