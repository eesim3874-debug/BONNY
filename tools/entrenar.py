"""Entrena la red neuronal del OCR con captchas sintéticos (solo numpy).

  python tools/entrenar.py                  (8000 captchas, ~1-2 min)
  python tools/entrenar.py 15000 C:\\Windows\\Fonts   (más datos + fuentes de Windows)

Guarda el modelo en app/modelo.npz.
"""
import os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np
import ocr, synth

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
WIN_OK = ("arialbd", "verdanab", "tahomabd", "segoeuib", "calibrib", "trebucbd", "framd",
          "gothicb", "seguisb", "corbelb", "candarab", "bahnschrift")


def fuentes(extra):
    fonts = synth.font_files()
    for d in extra:
        for f in os.listdir(d):
            if f.lower().split(".")[0] in WIN_OK:
                fonts.append(os.path.join(d, f))
    return fonts


def generar(n, fonts, seed=1):
    random.seed(seed); np.random.seed(seed)
    X, Y = [], []
    BASURA = len(ocr.ALPHABET)  # clase 36 = "esto no es una letra" (trozo o dos letras juntas)
    t0 = time.time()
    for i in range(n):
        img, text, masks = synth.captcha(fonts=fonts, masks=True)
        mask = ocr.clean(img, random.choice((110, 125, 140)))
        pieces = []
        for ch, gm in zip(text, masks):
            g = cv2.resize(gm, (mask.shape[1], mask.shape[0]), interpolation=cv2.INTER_NEAREST)
            g = cv2.dilate((g > 60).astype(np.uint8) * 255, ocr._K5, iterations=2)
            piece = cv2.bitwise_and(mask, g)
            if np.count_nonzero(piece) < 150:
                continue
            pieces.append(piece)
            piece = ocr.crop(piece)
            X.append(ocr.features(piece)); Y.append(ocr.ALPHABET.index(ch))
            if random.random() < 0.3:
                X.append(ocr.features(random.choice(ocr.augment(piece)[1:]))); Y.append(ocr.ALPHABET.index(ch))
        # ejemplos negativos: medias letras y parejas de letras pegadas
        for _ in range(2):
            if len(pieces) < 2:
                break
            if random.random() < 0.5:
                j = random.randrange(len(pieces) - 1)
                neg = cv2.bitwise_or(pieces[j], pieces[j + 1])
            else:
                p = pieces[random.randrange(len(pieces))]
                x, y, w, h = ocr.bbox(p)
                a, b = ocr._cut(p, random.uniform(-0.5, 0.5), x + w * random.uniform(0.3, 0.7), y + h / 2)
                neg = a if random.random() < 0.5 else b
                tot = np.count_nonzero(p); k = np.count_nonzero(neg)
                if not (0.25 * tot < k < 0.7 * tot):
                    continue
            if np.count_nonzero(neg) > 100:
                X.append(ocr.features(ocr.crop(neg))); Y.append(BASURA)
        if i and i % 2000 == 0:
            print(f"  {i}/{n} captchas · {len(X)} letras · {time.time()-t0:.0f}s", flush=True)
    return np.array(X, np.float32), np.array(Y, np.int64)


def entrenar(X, Y, epochs=40, hidden=(256, 128), lr=2e-3, wd=1e-4, seed=0):
    rng = np.random.default_rng(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Xn = (X - mu) / sd
    nv = len(X) // 10
    Xv, Yv, Xt, Yt = Xn[:nv], Y[:nv], Xn[nv:], Y[nv:]
    sizes = [X.shape[1], *hidden, len(ocr.ALPHABET) + 1]
    P = []
    for a, b in zip(sizes[:-1], sizes[1:]):
        P += [rng.normal(0, np.sqrt(2 / a), (a, b)).astype(np.float32), np.zeros(b, np.float32)]
    M = [np.zeros_like(p) for p in P]; V = [np.zeros_like(p) for p in P]; t = 0
    for ep in range(epochs):
        idx = rng.permutation(len(Xt))
        cur_lr = lr * (0.5 * (1 + np.cos(np.pi * ep / epochs)))
        for s in range(0, len(idx), 256):
            b = idx[s:s + 256]; x = Xt[b]; y = Yt[b]
            x = x + rng.normal(0, 0.05, x.shape).astype(np.float32)
            acts = [x]
            for k in range(0, len(P) - 2, 2):
                acts.append(np.maximum(0, acts[-1] @ P[k] + P[k + 1]))
            z = acts[-1] @ P[-2] + P[-1]
            z -= z.max(1, keepdims=True); e = np.exp(z); pr = e / e.sum(1, keepdims=True)
            g = pr; g[np.arange(len(y)), y] -= 1; g /= len(y)
            grads = [None] * len(P)
            for k in range(len(P) - 2, -1, -2):
                grads[k] = acts[k // 2].T @ g + wd * P[k]; grads[k + 1] = g.sum(0)
                if k:
                    g = (g @ P[k].T) * (acts[k // 2] > 0)
            t += 1
            for k in range(len(P)):
                M[k] = 0.9 * M[k] + 0.1 * grads[k]; V[k] = 0.999 * V[k] + 0.001 * grads[k] ** 2
                P[k] -= cur_lr * (M[k] / (1 - 0.9 ** t)) / (np.sqrt(V[k] / (1 - 0.999 ** t)) + 1e-8)
        if ep % 5 == 4 or ep == epochs - 1:
            h = Xv
            for k in range(0, len(P) - 2, 2):
                h = np.maximum(0, h @ P[k] + P[k + 1])
            acc = ((h @ P[-2] + P[-1]).argmax(1) == Yv).mean()
            print(f"  época {ep+1}/{epochs} · validación {100*acc:.1f}%", flush=True)
    return {"mu": mu, "sd": sd, **{f"p{k}": p for k, p in enumerate(P)}}


if __name__ == "__main__":
    import evaluar
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    n = int(args[0]) if args and args[0].isdigit() else 8000
    extra = [a for a in args[1:] if os.path.isdir(a)]
    fonts = fuentes(extra)
    print("Fuentes:", len(fonts))
    X, Y = generar(n, fonts)
    print("Letras:", len(X))
    model = entrenar(X, Y, epochs=25)
    path = os.path.join(ROOT, "app", "modelo.npz")
    nuevo = os.path.join(ROOT, "app", "modelo_nuevo.npz")
    np.savez_compressed(nuevo, **model)
    if "--comparar" in sys.argv and os.path.isfile(path):
        # solo se reemplaza el modelo si mejora en reales + sintéticos
        random.seed(777)
        prueba = evaluar.reales(os.path.join(ROOT, "samples"))
        sint = [synth.captcha(fonts=fonts) for _ in range(300)]
        res = {}
        for nombre, f in (("actual", path), ("nuevo", nuevo)):
            rec = ocr.Recognizer(f)
            r1 = evaluar.evaluar(prueba, rec, False)[0]; r2 = evaluar.evaluar(sint, rec, False)[0]
            res[nombre] = (r1, r2)
            print(f"  modelo {nombre}: reales {100*r1:.0f}% · sintéticos {100*r2:.1f}%")
        if res["nuevo"][0] >= res["actual"][0] and res["nuevo"][1] > res["actual"][1]:
            os.replace(nuevo, path); print("=> Se usa el modelo NUEVO")
        else:
            os.remove(nuevo); print("=> Se mantiene el modelo actual")
    else:
        os.replace(nuevo, path); print("Guardado", path)
