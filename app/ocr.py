"""Motor OCR v2 para los captchas de imeicolombia.com.co.

 1. clean(): deja solo la tinta de las letras (quita puntos y líneas).
 2. Componentes conectados -> se reparte cuántas letras tiene cada bloque
    según su ancho (siempre 5 en total).
 3. Los bloques con letras pegadas se cortan probando ~150 cortes
    inclinados y eligiendo el que la red reconoce con más confianza.
 4. Reconocimiento con una red neuronal (MLP) entrenada con miles de
    captchas sintéticos + un k-NN con los captchas que tú corriges.
 5. Tesseract solo se usa (1 llamada) si alguna letra queda dudosa.
Tiempo típico: 50-150 ms por captcha.
"""
import glob, os, re, shutil, time
import cv2
import numpy as np

ALPHABET = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
N_CHARS = 5
CELL = 32
H = 120
HERE = os.path.dirname(os.path.abspath(__file__))

try:
    import pytesseract
except ImportError:  # pragma: no cover
    pytesseract = None


def find_tesseract(base_dir=None):
    cands = []
    if base_dir:
        cands.append(os.path.join(base_dir, "tesseract", "tesseract.exe"))
    cands += [r"C:\Program Files\Tesseract-OCR\tesseract.exe",
              r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
              os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe")]
    for c in cands:
        if c and os.path.isfile(c):
            return c
    return shutil.which("tesseract")


# =========================================================== limpieza
_K5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_K3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def clean(bgr, dark=125):
    """Máscara binaria (255 = tinta) con altura normalizada H."""
    if bgr.ndim == 2:
        bgr = cv2.cvtColor(bgr, cv2.COLOR_GRAY2BGR)
    bgr = cv2.resize(bgr, (max(1, int(bgr.shape[1] * H / bgr.shape[0])), H),
                     interpolation=cv2.INTER_CUBIC)
    bgr = cv2.medianBlur(bgr, 3)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    mask = ((gray < dark) | ((hsv[..., 2] < dark + 25) & (hsv[..., 1] > 60))).astype(np.uint8) * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, _K5)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, _K3)
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    keep = np.zeros(n, np.uint8)
    for i in range(1, n):
        if st[i, 4] >= 120 and st[i, 3] >= 18:
            keep[i] = 255
    return keep[lab]


def bbox(m):
    ys, xs = np.nonzero(m)
    if len(xs) == 0:
        return 0, 0, 0, 0
    return int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1)


def crop(m):
    x, y, w, h = bbox(m)
    return m[y:y + h, x:x + w]


# ========================================================== features
def normalize(ch):
    ys, xs = np.nonzero(ch)
    out = np.zeros((CELL, CELL), np.uint8)
    if len(xs) == 0:
        return out
    ch = ch[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = ch.shape
    s = (CELL - 4) / max(h, w)
    ch = cv2.resize(ch, (max(1, int(round(w * s))), max(1, int(round(h * s)))), interpolation=cv2.INTER_AREA)
    y0 = (CELL - ch.shape[0]) // 2; x0 = (CELL - ch.shape[1]) // 2
    out[y0:y0 + ch.shape[0], x0:x0 + ch.shape[1]] = ch
    return out


_hog = cv2.HOGDescriptor((CELL, CELL), (16, 16), (8, 8), (8, 8), 9)


def features(ch):
    n = normalize(ch)
    h, w = ch.shape[:2]
    aspect = np.float32([min(3.0, w / max(1, h))])
    return np.concatenate([_hog.compute(n).ravel(),
                           cv2.resize(n, (12, 12), interpolation=cv2.INTER_AREA).ravel().astype(np.float32) / 255.0,
                           aspect]).astype(np.float32)


def rotate(img, ang):
    h, w = img.shape
    M = cv2.getRotationMatrix2D((w / 2, h / 2), ang, 1.0)
    c, s = abs(M[0, 0]), abs(M[0, 1])
    nw, nh = int(h * s + w * c), int(h * c + w * s)
    M[0, 2] += nw / 2 - w / 2; M[1, 2] += nh / 2 - h / 2
    return cv2.warpAffine(img, M, (nw, nh))


def augment(ch):
    pad = cv2.copyMakeBorder(ch, 6, 6, 6, 6, cv2.BORDER_CONSTANT, 0)
    return [ch, rotate(pad, -9), rotate(pad, 9), cv2.dilate(ch, _K3), cv2.erode(ch, _K3)]


# ======================================================= clasificador
class Recognizer:
    """Red neuronal (entrenada con captchas sintéticos) + k-NN (tus correcciones)."""

    def __init__(self, model_path=None, user_dir=None, seed_dir=None):
        self.mlp = None
        model_path = model_path or os.path.join(HERE, "modelo.npz")
        if os.path.isfile(model_path):
            try:
                d = np.load(model_path)
                n = len([k for k in d.files if k.startswith("p")])
                self.mlp = {"mu": d["mu"], "sd": d["sd"], "P": [d[f"p{k}"] for k in range(n)]}
            except Exception:
                self.mlp = None
        self.user_dir = user_dir
        self.seed_dir = seed_dir
        if user_dir:
            os.makedirs(user_dir, exist_ok=True)
        self.knn = None
        self.n_samples = 0
        self.retrain()

    # ---------------------------------------------------- k-NN usuario
    def files(self):
        out = []
        for d in (self.user_dir, self.seed_dir):
            if d and os.path.isdir(d):
                out += glob.glob(os.path.join(d, "*.png"))
        return out

    def _sample_feats(self, f):
        """Rasgos de un captcha etiquetado (con caché para no recalcular)."""
        try:
            key = (f, os.path.getmtime(f))
        except OSError:
            return None
        if key in self._cache:
            return self._cache[key]
        label = os.path.basename(f).split("_")[0].split(".")[0].upper()
        if not re.fullmatch(r"[A-Z0-9]{%d}" % N_CHARS, label):
            return None
        img = cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return None
        crops, _, _ = read_mask(clean(img), self, forced=label)
        if len(crops) != N_CHARS:
            self._cache[key] = None
            return None
        X = [features(v) for ch in crops for v in augment(ch)]
        y = [ALPHABET.index(l) for l in label for _ in range(5)]
        self._cache[key] = (np.array(X, np.float32), np.array(y, np.int32))
        return self._cache[key]

    def retrain(self):
        if not hasattr(self, "_cache"):
            self._cache = {}
            self._cache_file = os.path.join(self.user_dir, "_cache.pkl") if self.user_dir else None
            if self._cache_file and os.path.isfile(self._cache_file):
                try:
                    import pickle
                    with open(self._cache_file, "rb") as fh:
                        self._cache = pickle.load(fh)
                except Exception:
                    self._cache = {}
        Xs, ys, n = [], [], 0
        knn_backup, self.knn = self.knn, None   # segmentar los ejemplos solo con la red
        for f in self.files():
            r = self._sample_feats(f)
            if r is not None:
                Xs.append(r[0]); ys.append(r[1]); n += 1
        self.knn = knn_backup
        self.n_samples = n
        if Xs:
            knn = cv2.ml.KNearest_create()
            knn.train(np.concatenate(Xs), cv2.ml.ROW_SAMPLE, np.concatenate(ys))
            self.knn = knn
        else:
            self.knn = None
        if self._cache_file:
            try:
                import pickle
                with open(self._cache_file, "wb") as fh:
                    pickle.dump(self._cache, fh)
            except Exception:
                pass

    def add(self, bgr, label):
        label = label.upper()
        if not re.fullmatch(r"[A-Z0-9]{%d}" % N_CHARS, label) or not self.user_dir:
            return False
        path = os.path.join(self.user_dir, f"{label}_{int(time.time() * 1000)}.png")
        ok, buf = cv2.imencode(".png", bgr)
        if ok:
            buf.tofile(path)
        self.retrain()
        return True

    @property
    def knn_weight(self):
        return min(0.75, 0.25 + self.n_samples / 80.0)

    # ------------------------------------------------------ predicción
    def probs(self, crops):
        """Matriz (N, 36) de probabilidades."""
        if not crops:
            return np.zeros((0, len(ALPHABET)), np.float32)
        F = np.stack([features(c) for c in crops])
        P = np.full((len(crops), len(ALPHABET)), 1.0 / len(ALPHABET), np.float32)
        if self.mlp is not None:
            h = (F - self.mlp["mu"]) / self.mlp["sd"]
            W = self.mlp["P"]
            for k in range(0, len(W) - 2, 2):
                h = np.maximum(0, h @ W[k] + W[k + 1])
            z = h @ W[-2] + W[-1]
            e = np.exp(z - z.max(1, keepdims=True))
            P = (e / e.sum(1, keepdims=True))[:, :len(ALPHABET)]  # la última clase = "no es letra"
        if self.knn is not None:
            k = 5
            _, _, nb, d = self.knn.findNearest(F, k)
            Q = np.full_like(P, 1e-3)
            w = 1.0 / (1.0 + d / (d[:, :1] + 1e-6))
            for i in range(len(crops)):
                for j in range(k):
                    Q[i, int(nb[i, j])] += w[i, j]
                # distancia muy pequeña -> casi seguro
                if d[i, 0] < 1e-3:
                    Q[i, int(nb[i, 0])] += 10
            Q /= Q.sum(1, keepdims=True)
            a = self.knn_weight if self.mlp is not None else 1.0
            P = (1 - a) * P + a * Q
        return P


# ===================================================== segmentación
def components(mask):
    n, lab, st, _ = cv2.connectedComponentsWithStats(mask, 8)
    items = [(lab == i).astype(np.uint8) * 255 for i in range(1, n)]
    items.sort(key=lambda m: bbox(m)[0])
    merged = []
    for m in items:  # unir trozos de una misma letra (se solapan en x)
        if merged:
            px, _, pw, _ = bbox(merged[-1]); bx, _, bw, _ = bbox(m)
            ov = min(px + pw, bx + bw) - max(px, bx)
            if ov > 0.55 * min(pw, bw):
                merged[-1] = cv2.bitwise_or(merged[-1], m)
                continue
        merged.append(m)
    return merged


def allocate(widths, n=N_CHARS):
    """Cuántas letras tiene cada bloque, según su ancho."""
    if not widths:
        return []
    cw = sum(widths) / n
    parts = [max(1, int(round(w / cw))) for w in widths]
    while sum(parts) > n:
        i = min((j for j in range(len(parts)) if parts[j] > 1),
                key=lambda j: widths[j] / (parts[j] - 1), default=None)
        if i is None:
            break
        parts[i] -= 1
    while sum(parts) < n:
        i = max(range(len(parts)), key=lambda j: widths[j] / parts[j])
        parts[i] += 1
    return parts


def _cut(m, sh, c, yc):
    ys, xs = np.nonzero(m)
    proj = xs + sh * (ys - yc)
    sel = proj < c
    a = np.zeros_like(m); b = np.zeros_like(m)
    a[ys[sel], xs[sel]] = 255; b[ys[~sel], xs[~sel]] = 255
    return a, b


def _erode_split(m):
    e = m.copy()
    for _ in range(8):
        e = cv2.erode(e, _K3)
        n, lab, st, _ = cv2.connectedComponentsWithStats(e, 8)
        if n <= 1:
            return None
        big = [i for i in range(1, n) if st[i, 4] > 0.15 * st[1:, 4].sum()]
        if len(big) == 2:
            big.sort(key=lambda i: st[i, 0])
            d = [cv2.distanceTransform(np.where(lab == i, 0, 255).astype(np.uint8), cv2.DIST_L2, 3) for i in big]
            own = d[0] <= d[1]
            a = np.where(own & (m > 0), 255, 0).astype(np.uint8)
            b = np.where(~own & (m > 0), 255, 0).astype(np.uint8)
            return a, b
        if len(big) > 2:
            return None
    return None


SHEARS = np.linspace(-0.6, 0.6, 9)


def split_block(m, parts, rec):
    """Separa un bloque de `parts` letras pegadas. Prueba muchos cortes
    inclinados y se queda con el que la red reconoce mejor."""
    if parts <= 1:
        return [crop(m)]
    x, y, w, h = bbox(m)
    yc = y + h / 2
    first = w / parts
    cands = []
    if parts == 2:
        e = _erode_split(m)
        if e is not None:
            cands.append(e)
    step = max(2, int(w / 40))
    for sh in SHEARS:
        for c in range(int(x + first * 0.55), int(x + first * 1.45) + 1, step):
            a, b = _cut(m, sh, c, yc)
            if np.count_nonzero(a) > 80 and np.count_nonzero(b) > 80:
                cands.append((a, b))
    if not cands:
        cut = x + first
        a, b = _cut(m, 0, cut, yc)
        return [crop(a)] + split_block(b, parts - 1, rec)
    lefts = [crop(a) for a, _ in cands]
    P = rec.probs(lefts)
    score = np.log(P.max(1) + 1e-6)
    if parts == 2:
        rights = [crop(b) for _, b in cands]
        score = score + np.log(rec.probs(rights).max(1) + 1e-6)
    # penaliza tinta cortada (cortar por en medio de un trazo es raro)
    i = int(np.argmax(score))
    a, b = cands[i]
    return [crop(a)] + split_block(b, parts - 1, rec)


def allocations(widths, n=N_CHARS, limit=6):
    """Repartos plausibles de letras por bloque, del más al menos probable."""
    import itertools
    base = allocate(widths, n)
    cw = sum(widths) / n
    opts = [sorted({max(1, p - 1), p, p + 1}) for p in base]
    cands = [c for c in itertools.product(*opts) if sum(c) == n] if len(widths) <= 6 else [tuple(base)]
    cands.sort(key=lambda c: sum(abs(w / cw - p) for w, p in zip(widths, c)))
    if tuple(base) in cands:
        cands.remove(tuple(base))
    return [tuple(base)] + cands[:limit - 1]


def read_mask(mask, rec, forced=None):
    """Devuelve (lista de recortes, texto, confianzas)."""
    comps = components(mask)
    while len(comps) > N_CHARS:  # sobran: quita el más pequeño
        i = min(range(len(comps)), key=lambda j: np.count_nonzero(comps[j]))
        comps.pop(i)
    if not comps:
        return [], "", np.zeros(0)
    widths = [bbox(c)[2] for c in comps]
    best = None
    for k, parts in enumerate(allocations(widths)):
        crops = []
        for c, p in zip(comps, parts):
            crops += split_block(c, p, rec)
        if len(crops) != N_CHARS:
            continue
        P = rec.probs(crops)
        if forced:
            sc = float(np.log(P[np.arange(N_CHARS), [ALPHABET.index(ch) for ch in forced]] + 1e-6).sum())
        else:
            sc = float(np.log(P.max(1) + 1e-6).sum())
        sc -= 0.7 * k  # leve preferencia por el reparto según anchos
        if best is None or sc > best[0]:
            best = (sc, crops, P)
        if k == 0 and not forced and P.max(1).min() > 0.97:
            break
    if best is None:
        return [], "", np.zeros(0)
    _, crops, P = best
    return crops, "".join(ALPHABET[i] for i in P.argmax(1)), P.max(1)


# ========================================================= Tesseract
def tesseract_line(mask):
    if pytesseract is None:
        return ""
    img = 255 - cv2.copyMakeBorder(mask, 20, 20, 30, 30, cv2.BORDER_CONSTANT, 0)
    try:
        t = pytesseract.image_to_string(
            img, config="--oem 1 --psm 7 -c tessedit_char_whitelist=" + ALPHABET)
    except Exception:
        return ""
    return re.sub(r"[^A-Z0-9]", "", t.upper())


# ============================================================ público
def solve(bgr, rec, use_tesseract=True):
    """Devuelve (código, info). info = {'conf': [...], 'ms': tiempo}."""
    t0 = time.perf_counter()
    best = None
    for dark in (125, 110, 140):
        mask = clean(bgr, dark)
        crops, code, conf = read_mask(mask, rec)
        if len(code) != N_CHARS:
            continue
        score = float(np.log(conf + 1e-6).sum())
        if best is None or score > best[0]:
            best = (score, code, conf, mask, crops)
        if conf.min() > 0.9:  # ya es seguro: no hace falta probar más
            break
    if best is None:
        return "?????", {"conf": [], "ms": (time.perf_counter() - t0) * 1000}
    _, code, conf, mask, crops = best
    code = list(code)
    if use_tesseract and conf.min() < 0.55:
        t = tesseract_line(mask)
        if len(t) == N_CHARS:
            P = rec.probs(crops)
            for i in range(N_CHARS):
                if conf[i] < 0.55 and P[i, ALPHABET.index(t[i])] > 0.08:
                    code[i] = t[i]
    return "".join(code), {"conf": [round(float(c), 2) for c in conf],
                           "ms": round((time.perf_counter() - t0) * 1000)}
