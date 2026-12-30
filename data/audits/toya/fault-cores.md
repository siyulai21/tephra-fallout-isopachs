# Tōya in the Asanai dune, Akita

[Akita Prefecture FY2001, 能代断層](https://www.hp1039.jishin.go.jp/danso/Akita6/mokuji.htm) · [Original file hashes](iwanai-provenance.json) · [Register](../../inputs/toya-phases.csv)

**AK01-B7, about 5 cm** at B-7-Y. The [uplifted side, §3-3-1(1)](https://www.hp1039.jishin.go.jp/danso/Akita6/3-3-1-1.htm) explicitly identifies pale pink Tōya fall ash 14.5 m below the dune crest at elevation 25.5 m. The authors separately give a local thickness of approximately 5 cm. Use that rounded field estimate. [§2-2-2(2)](https://www.hp1039.jishin.go.jp/danso/Akita6/2-2-2-2.htm) and [Fig. 2-2-9](https://www.hp1039.jishin.go.jp/danso/Akita6/figures/f2-2-9.jpg) confirm the B-7 to B-7-Y tie, the marker and continuing medium sand, with peat far above at 4.5 m and silt below at 19–21 m. At 1:500 the marker stroke cannot independently measure this bed. The stated age of 110–115 ka is assigned. Infer a complete undivided local bed from the isolated fall layer in a continuous rotary core, conditional on retention during dune migration. There is no unique source pulse. Test omission for possible wind redistribution.

## Companion holes

* [Table 2-2-1](https://www.hp1039.jishin.go.jp/danso/Akita6/figures/t2-2-1.gif) distinguishes the initial B-7 plan (20 m), changed plan (35 m) and actual depth (46 m). The 35 m on the locator is planned depth. B-6, 8 and 9 reached 137, 80 and 35 m. All four have separate logs. The silt correlation to B-9 gives no ash width. The deeper tentative Yk-Yd pumice in B-6 and B-8 and the younger floating pumice are unrelated.
* [Fig. 2-2-10](https://www.hp1039.jishin.go.jp/danso/Akita6/figures/f2-2-10.jpg) repeats B-8. The shallow G-1 to 3 and G-9 to 11 series adds no Tōya correlation. To-a and To-H are Towada. Other dots locate the Yoneshiro and Hachirōgata campaigns. No other local Tōya thickness emerged from the report search. Table 2-3-1 is named in §2-3-2 without a working image link. Both GIF and JPG lookups returned 404. Reopen if detailed analyses revise the assignment.
* Nomura et al. (2000) at 逆川 about 2 km north provide a separate elevation comparison. The reported difference of 1.5 m measures relief between marker horizons. No additional fall thickness follows. Among the 153 earlier registered sites, T043 and T042 lie nearest at 4.20 km each. Both are older field localities distinct from this borehole.

## Position

[Methods, §2-2-1(1)](https://www.hp1039.jishin.go.jp/danso/Akita6/2-2-1-1.htm) · [Numbered original Fig. 2-2-1](https://www.hp1039.jishin.go.jp/danso/Akita6/figures/f2-2-1.jpg) · [GSI](https://maps.gsi.go.jp/#15/40.134148/140.027258/)

No station coordinates appear in the position description or quantity register. Use the green B-7 point at (367,890), on the ridge east of Lake Asanai, in the 911 × 1352 native map. The adjacent B-9 lies to the east. The green points identify planned survey locations. Retain B-7 as a proxy for its executed collar since the text confirms the ridge position. Nine road and field junction controls give a maximum fitted residual of 12.9 mosaic pixels (47 m). One map pixel spans about 15.4 m, the marker about 120 m. Allow 150 m including possible drilling offsets. [GSI terrain](https://cyberjapandata2.gsi.go.jp/general/dem/scripts/getelevation.php?lon=140.027258&lat=40.134148&outtype=JSON) gives 41 m against a collar of 40 m. No terrain elevation was used for registration.

## Search on 30 December 2026 UTC

The earthquake headquarters archive was searched through the Hokkaidō, Aomori, Iwate and Akita contents and linked survey chapters. The [Orizume description](https://www.hp1039.jishin.go.jp/danso/Aomori2/3-2-4-2.htm) includes Tōya in 7 m of combined tephra at exposure 2. No width follows without contacts. At 6 the near-horizon ash remains unidentified. CiNii queries included 洞爺 火山灰 断層 地形, 洞爺火山灰 石狩 樽川, 秋田 浅内沼 ボーリング B-7, 能代断層 浅内沼, 逆川 野村 洞爺 and 洞爺火山灰 テフラ 海底 KH81. No collar coordinates or new paired marine contacts emerged. OpenAlex offshore queries for Tōya and 1150A returned 429. GSJ Open File 775 supplied no new resolved local width. Seek the Nomura section log and the executed borehole survey if released.

## Replay the numbered map and close-ups

The [original plate](https://www.hp1039.jishin.go.jp/danso/Akita6/figures/f2-2-1.jpg) remains with the publisher. Use native pixels measured from the top left, right and down. No permission to redistribute this base map was established. Match junctions against [GSI standard mapping](https://maps.gsi.go.jp/) at zoom 15, tiles x 29128–29133, y 12385–12389. Join 256 px tiles from the northwest corner, using `https://cyberjapandata.gsi.go.jp/xyz/std/15/{x}/{y}.png`. Each row below gives map x,y then GSI mosaic X,Y. Fit translation, uniform scale and rotation for the small area. The historical datum is unspecified. Treat the geographic output of inverse Web Mercator as WGS84. No independent horizontal controls were withheld.

The coefficients c, d, e, f are approximately 4.2164924, −0.0032203, −1142.7259, −2643.9008. The accepted point maps to (407.59, 1107.6) in the mosaic. Rounding the output to six decimals preserves the calculation. The other mark is for location comparison only.

```python
from pathlib import Path
from hashlib import sha256
from math import atan, degrees, pi, sinh
import numpy as np
from PIL import Image, ImageDraw

# Save the linked map locally under its original filename.
source = Path("f2-2-1.jpg")
assert sha256(source.read_bytes()).hexdigest() == "5b9fd7c3890090d34e73e792bf0174f2b98e512bff52ba4fcde3b852ceb43b8d"
raw = Image.open(source).convert("RGB")
overlay = raw.copy()
pen = ImageDraw.Draw(overlay)
pairs = [
    (319.5, 722.75, 210, 415),
    (447, 753.25, 750, 530),
    (534.5, 752.25, 1114, 518),
    (470.75, 819.5, 848, 812),
    (376.25, 862.75, 437, 988),
    (386.75, 845.75, 494, 923),
    (348.5, 846.5, 333, 921),
    (358, 878.5, 367, 1057),
    (355.75, 912.5, 353, 1205)]
x,y,X,Y = np.array(pairs).T
one,zero = np.ones(len(x)),np.zeros(len(x))
M = np.r_[np.c_[x,-y,one,zero],np.c_[y,x,zero,one]]
c,d,e,f = np.linalg.lstsq(M,np.r_[X,Y],rcond=None)[0]
print(c,d,e,f)
for i,(x,y) in enumerate(zip(x,y),1):
    pen.rectangle((x-3,y-3,x+3,y+3),outline="blue")
    pen.text((x+5,y+5),str(i),fill="blue")
for name,x,y in [('AK01-B7', 367, 890), ('B-9', 404, 905)]:
    u = (29128+(c*x-d*y+e)/256)/32768
    v = (12385+(d*x+c*y+f)/256)/32768
    print(name,360*u-180,degrees(atan(sinh(pi*(1-2*v)))))
    pen.ellipse((x-11,y-11,x+11,y+11),outline="red",width=2)
    pen.text((x+13,y-20),name,fill="red")
    box = (x-72,y-64,x+72,y+64)
    raw.crop(box).save(name+"-original.png")
    overlay.crop(box).save(name+"-marked.png")
overlay.save("AK01-B7-locations.png")
```
