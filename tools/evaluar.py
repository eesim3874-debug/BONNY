"""Mide la precisión del OCR.

  python tools/evaluar.py samples                      captchas reales etiquetados (CODIGO.png / CODIGO_x.png)
  python tools/evaluar.py "%APPDATA%\\ImeiOCR\\dataset"   tus correcciones
  python tools/evaluar.py --sintetico 300              captchas sintéticos
"""
import glob, os, random, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "app"))
sys.path.insert(0, os.path.dirname(__file__))
import cv2, numpy as np
import ocr


def evaluar(pares, rec, verbose=True):
    ok = chars = 0; t = time.perf_counter()
    for img, label in pares:
        code, _ = ocr.solve(img, rec, use_tesseract=False)
        ok += code == label; chars += sum(a == b for a, b in zip(code, label))
        if verbose:
            print(f"{'OK ' if code == label else 'MAL'} {label} -> {code}")
    n = max(1, len(pares))
    return ok / n, chars / (5 * n), (time.perf_counter() - t) / n * 1000


def reales(folder):
    out = []
    for f in sorted(glob.glob(os.path.join(os.path.expandvars(folder), "*.png"))):
        label = os.path.basename(f).split("_")[0].split(".")[0].upper()
        if len(label) == 5:
            out.append((cv2.imdecode(np.fromfile(f, np.uint8), cv2.IMREAD_COLOR), label))
    return out


if __name__ == "__main__":
    rec = ocr.Recognizer()  # solo la red, sin k-NN, para no hacer trampa
    if "--sintetico" in sys.argv:
        import synth
        n = int(sys.argv[-1]) if sys.argv[-1].isdigit() else 300
        random.seed(12345)
        pares = [synth.captcha() for _ in range(n)]
        acc, cacc, ms = evaluar(pares, rec, verbose=False)
    else:
        acc, cacc, ms = evaluar(reales(sys.argv[1] if len(sys.argv) > 1 else "samples"), rec)
    print(f"\nCaptchas completos: {100*acc:.1f}%  ·  letras: {100*cacc:.1f}%  ·  {ms:.0f} ms por captcha")
