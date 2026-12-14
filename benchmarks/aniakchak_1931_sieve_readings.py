"""Optional local reading aid for Nicholson (2003) Appendix B.

Needs Pillow and DejaVu Sans Mono. Keep rendered page fragments private.
Black = local scan. Blue = text-layer candidate, with the percent sign
and stray underscores suppressed for the comparison. Read the unabridged
candidates in text-layer.csv.
"""

from __future__ import annotations

from PIL import Image, ImageDraw, ImageFont

from .aniakchak_1931_sieve_sources import CUM, INDEX, MASS, centers


def cell(img, x, y, w, h):
    return img.crop((round(x-w), round(y-h), round(x+w), round(y+h)))


def column(path, row, font):
    with Image.open(path) as img:
        img.draft("L", (3000, 2100))
        scan = img.convert("L")
    z = 300/72  # JPEG draft at half the 600 dpi native resolution
    x = float(row["x_pt"])*z
    y = float(row["y_pt"])*z
    wide = row["layout"] == "wide"
    panel = Image.new("RGB", (352, 726), "white")
    draw = ImageDraw.Draw(panel)
    blue = "#01639b"
    draw.rectangle((1, 1, 350, 724), outline="#7f9d92", width=1)
    draw.text((5, 4), row["page"], font=font, fill="#8d6300")
    for i, key in enumerate(INDEX):
        dx, dy, w, _ = centers(wide)[key]
        c = cell(scan, x+z*dx, y+z*dy, z*w, 19)
        c = c.resize((int(c.width*.615), 24), Image.Resampling.LANCZOS)
        if i == 0:
            left, top, dest = 2, 27, 167
        elif i in (1, 9):
            left = 3 if i == 1 else 178
            top, dest = 55, left+105
        else:
            left = 14+(i % 2)*175
            top, dest = 58+(i//2)*26, left+89
        panel.paste(c, (left, top))
        candidate = row[key].replace("%", "").strip("_")
        draw.text((dest, top+3), candidate, font=font, fill=blue)
    c = scan.crop((round(x+z*54), round(y+z*22.2), round(x+z*125.75), round(y+z*199.2)))
    panel.paste(c.resize((184, 444), Image.Resampling.LANCZOS), (8, 202))
    for i in range(20):
        for j, key in enumerate((MASS[i], CUM[i])):
            pos = (195+j*83, 205+round(i*22.2))
            draw.text(pos, row[key].rjust(7), font=font, fill=blue)
    dx = 393 if wide else 171
    c = scan.crop((round(x+z*(dx-(240 if wide else 39))), round(y+z*389.5),
                   round(x+z*(dx+13)), round(y+z*410)))
    panel.paste(c.resize((min(round(c.width*.4), 337), 58), Image.Resampling.LANCZOS),
                (8, 661))
    return panel


def inspect(paths, rows, out):
    out.mkdir(parents=True, exist_ok=True)
    font = ImageFont.truetype("DejaVuSansMono.ttf", 15)
    for start in range(0, len(rows), 4):
        canvas = Image.new("RGB", (352*4, 726), "white")
        for j, row in enumerate(rows[start:start+4]):
            canvas.paste(column(paths[start+j], row, font), (352*j, 0))
        with (out/f"cmp{rows[start]['page']}.png").open("xb") as f:
            canvas.save(f, "PNG")
