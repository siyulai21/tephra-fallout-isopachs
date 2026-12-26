# Aso-4 at Shirouma and Adachi

Reviewed 26 December 2026. These decisions apply to the expanded survey. The earlier occurrence inventory preserves the prior interpretation.

## SHIROUMA-IS87

[Ito & Shimizu (1987)](https://doi.org/10.5026/jgeography.96.2_112), pp. 113–117, Figs. 1–3, Table 1 and photo 2-1, describe a November 1985 trench on the Yoshihara terminal moraine on the right bank of the Matsukawa Kitamata. The orange to reddish brown bed extends almost continuously through the exposure in layer 10 at about 245 cm depth, about 30 cm above till. The authors give **3 cm mean and 5 cm maximum** on p. 114. Use the mean once. The maximum describes lateral variation. Neither depth measures ash thickness. The till, layer 10 host, overlying EPm pumice and shallower reworked layer 3 are separate. Glass and mineral indices and the position below EPm support Aso-4. Treat the enclosed local bed as complete. The authors interpret it as co-ignimbrite ash, without distinguishing the source pulses.

The earlier Aso-4 register has no Matsukawa Kitamata or Shirouma trench. The closest fitted section, TKN-2004, lies 28.5 km away. Machida station 4a, an unquantified trace, is 20.0 km away. Only one trench mark occurs on Fig. 1. Fig. 2 relocates it on a geomorphological diagram. Neither the 1263 m spot height nor the head of the broad pointer is a second site.

### Trench position

The article supplies an elevation and a map. A search under Matsukawa Kitamata, 松川北股入, 白馬岳, 葭原 and the authors' names found no tabulated trench coordinates. Use the centre of the cross on the [Fig. 1 source map, p. 113](https://www.jstage.jst.go.jp/article/jgeography1889/96/2/96_2_112/_pdf#page=2). The PDF has SHA-256 `38c401236d43638c6cce771d6dc8ed584bf413bf3b32574fbbcfb60c8a31ce6a`, 516 × 729 pt, rotation 0°. Reproduce the numbered overlay and close-up locally from the publisher's source. Rights to redistribute the society's scan of the GSI 1:25,000 Shirouma sheet were not established.

```sh
pdftoppm -f 2 -l 2 -scale-to 4000 -singlefile -x 1310 -y 1430 -W 1260 -H 1600 -png 96_2_112.pdf shirouma
magick shirouma.png -fill none -stroke red -strokewidth 4 -draw 'circle 518,781 551,781' -pointsize 35 -draw 'text 550,745 "1"' shirouma-1.png
magick shirouma-1.png -crop 340x280+340+640 +repage shirouma-1-detail.png
```

Coordinates below are pixels in this crop before annotation, measured from its upper left, right and down, with pixel centres at half integers. The 1 km bar spans about 444 pixels (2.25 m/pixel). The 137°49′ E ticks are at (496,111) and (504,1508). The 36°44′ N tick lies at (139,688), with the 36°43′ N edge about 820 pixels south. The frame rises about 5 pixels per 1000 to the right. Over this small area use the bar, frame and local longitude scale of 89.3 km/degree. For the single mark **1**, the 16-pixel dot at (518,781) has a footprint of about 36 m. Reinspection on the 1320-pixel-high page places its centre at (603,730), within two full-resolution pixels of the first pick.

```python
from pyproj import Transformer

x, y = 518, 781
longitude = 137 + 49/60 + (x - 496 - (y - 111)*8/1397)/(444*89.3)
latitude = 36 + 44/60 - (y - 688 + (x - 139)*0.005)/820/60
print(Transformer.from_crs(4301, 4326, always_xy=True).transform(longitude, latitude))
```

The printed coordinates are 137.817125° E, 36.731405° N under the assumed Tokyo datum of the 1987 map. The Bessel-to-WGS84 translation (−146.414, 507.337, 680.507 m) gives **137.81402° E, 36.73447° N**. [GSI's elevation service](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=137.8140166&lat=36.7344723&outtype=JSON) returns 1247.3 m against the text's 1250 m. This checks the terrain only. There is no independent horizontal station control. Treat the location as approximate to tens of metres or more. The 5 cm alternative and exclusion of the whole trench are the relevant sensitivity cases.

## ASO-LEGACY-018

[Machida, Arai & Momose (1985)](https://doi.org/10.18940/kazanc.30.2_49), Table 1 p. 53, Fig. 5 and p. 62 §4, identify the 4 cm bed at 5a, Adachi in Kawasaki, Miyagi. They credit the unpublished Soda and Yagi observation above Medeshima ash and below Kawasaki scoria. The printed 140°39.5′ E, 38°13.0′ N on the Tokyo datum transform to 140.654913° E, 38.219642° N, consistent with the stored station at three decimal places.

[Yagi & Soda (1989)](https://doi.org/10.5026/jgeography.98.7_871), pp. 875 and 878–879, Figs. 2–3, give the same locality, 4 cm and bounding beds at Loc. 1. The orange glassy fine ash Kw-1 occurs in patches in weathered ash soil. Coloured bubble-wall glass, high refractive index and major elements identify Aso-4. Preserve **≥4 cm** at a partial section, conditional on no local concentration or introduction of ash into the patch. The continuous thickness before disturbance is uncertain. Keep the previous point reading as the alternative. Loc. 2's 2 cm Kw-2 above the scoria is AT. Onk1-1 at Onikobe has a 5 cm reading within the existing 5–10 cm AS8 interval, near the Onk1-4 Tōya station. No additional station is supported by those records.

PDF SHA-256 values are `db4cb3dc9a21fe785dbd3d3b14afa0caba4bbee510cf119308c3096e37279a14` (Machida et al.) and `167eb7761c506e4436193f1864ebad4841eb8ef93172e05b8db389bf31f7d861` (Yagi & Soda).
