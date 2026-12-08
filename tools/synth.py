"""Generador de captchas sintéticos parecidos a los de imeicolombia.com.co.
Se usa para entrenar la red (miles de ejemplos sin etiquetar a mano)."""
import glob, os, random
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
INK = [(74, 32, 80), (31, 77, 58), (29, 42, 80), (55, 40, 95), (40, 70, 70),
       (90, 30, 60), (25, 35, 45), (60, 60, 110)]
LINE = [(120, 170, 120), (150, 130, 200), (110, 160, 190), (200, 150, 170), (60, 110, 80), (80, 80, 140)]


def font_files(extra_dirs=()):
    here = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fonts")
    files = glob.glob(os.path.join(here, "*.[ot]tf"))
    for d in extra_dirs:
        files += [f for f in glob.glob(os.path.join(d, "*")) if f.lower().endswith((".ttf", ".otf"))]
    return files


def _jitter(c, d=18):
    return tuple(max(0, min(255, v + random.randint(-d, d))) for v in c)


def background(w, h):
    base = random.randint(228, 250)
    img = Image.new("RGB", (w, h), (base, base, base + random.randint(-4, 4)))
    d = ImageDraw.Draw(img)
    for _ in range(random.randint(250, 700)):             # puntos de colores
        x, y = random.randrange(w), random.randrange(h)
        col = tuple(random.randint(120, 245) for _ in range(3))
        r = random.choice((0, 0, 1))
        d.ellipse((x - r, y - r, x + r, y + r), fill=col)
    return img


def lines(img, n=None):
    d = ImageDraw.Draw(img); w, h = img.size
    for _ in range(n if n is not None else random.randint(2, 4)):
        y0 = random.uniform(0.2, 0.9) * h; amp = random.uniform(2, 10)
        f = random.uniform(0.005, 0.03); ph = random.uniform(0, 6.28)
        tilt = random.uniform(-0.15, 0.15)
        pts = [(x, y0 + amp * np.sin(f * x + ph) + tilt * x) for x in range(0, w, 3)]
        d.line(pts, fill=_jitter(random.choice(LINE), 25), width=random.choice((1, 1, 2)))


def glyph(ch, font, size):
    f = ImageFont.truetype(font, size)
    l, t, r, b = f.getbbox(ch)
    im = Image.new("L", (r - l + 20, b - t + 20), 0)
    ImageDraw.Draw(im).text((10 - l, 10 - t), ch, font=f, fill=255)
    ang = random.uniform(-30, 30)
    sh = random.uniform(-0.25, 0.25)
    im = im.transform(im.size, Image.AFFINE, (1, sh, -sh * im.size[1] / 2, 0, 1, 0), Image.BICUBIC)
    im = im.rotate(ang, Image.BICUBIC, expand=True)
    sx = random.uniform(0.85, 1.15)
    im = im.resize((max(1, int(im.size[0] * sx)), im.size[1]), Image.BICUBIC)
    return im.crop(im.getbbox())


def captcha(text=None, fonts=None, w=None, h=None, masks=False):
    """Devuelve (imagen BGR numpy, texto[, máscaras de cada letra])."""
    fonts = fonts or font_files()
    text = text or "".join(random.choice(ALPHABET) for _ in range(5))
    h = h or random.randint(60, 75); w = w or int(h * random.uniform(3.2, 3.7))
    img = background(w, h)
    font = random.choice(fonts)
    size = int(h * random.uniform(0.62, 0.8))
    gl = [glyph(c, font if random.random() < 0.85 else random.choice(fonts), size) for c in text]
    total = sum(g.size[0] for g in gl)
    gap = (w * random.uniform(0.85, 0.97) - total) / 5
    x = random.uniform(2, 8)
    ms = []
    for g in gl:
        y = int((h - g.size[1]) / 2 + random.uniform(-0.12, 0.12) * h)
        layer = Image.new("RGB", g.size, _jitter(random.choice(INK)))
        img.paste(layer, (int(x), max(0, y)), g)
        if masks:
            m = Image.new("L", (w, h), 0); m.paste(g, (int(x), max(0, y)))
            ms.append(np.array(m))
        x += g.size[0] + gap + random.uniform(-0.45, 0.25) * g.size[0] * 0.4
    lines(img)
    arr = np.array(img)[:, :, ::-1].copy()
    return (arr, text, ms) if masks else (arr, text)


if __name__ == "__main__":
    import cv2
    rows = [cv2.resize(captcha()[0], (300, 90)) for _ in range(6)]
    cv2.imwrite("synth_preview.png", np.vstack(rows))
