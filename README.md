# ImeiOCR v2 · Rellenar código para IMEI Colombia

Ventana de escritorio (Windows) que abre <https://www.imeicolombia.com.co/> y rellena el
captcha de «Verificación de seguridad» y lo copia al portapapeles.

* **✎ Rellenar código** (o **F2**): lee el captcha actual y lo escribe en el campo.
* **⚡ Auto**: lo hace solo cada vez que aparece un captcha nuevo (al cargar la página o al
  pulsar el botón de recargar imagen). Se recuerda entre sesiones.
* **✓ Corregir y aprender** (o Enter en la casilla): si alguna vez falla, corrige el código;
  se vuelve a rellenar y la app aprende de ese ejemplo.

## Qué cambió respecto a la v1

| | v1 | v2 |
|---|---|---|
| Motor | Tesseract (~40 llamadas por captcha) | Red neuronal propia, Tesseract solo de respaldo |
| Tiempo | 5–10 s | 0,05–0,2 s |
| Captchas de ejemplo | 3 de 4 | 4 de 4 |
| Letras pegadas (DR, ZP…) | corte fijo | prueba ~150 cortes y elige el que la red reconoce mejor |

La red se entrena con miles de captchas sintéticos que imitan los reales (fondo con puntos,
líneas de colores, letras giradas e inclinadas, varias fuentes). En captchas sintéticos acierta
~88 % completos / ~97 % de letras; tus correcciones se suman encima con un k‑NN.

## Compilar con GitHub Actions

1. Sube esta carpeta a un repositorio (incluida `.github/`).
2. **Actions → Compilar ImeiOCR (Windows)** se ejecuta en cada push (o *Run workflow*).
   El workflow reentrena la red con 15 000 captchas y las fuentes de Windows, y **solo**
   la sustituye si mejora en las pruebas.
3. Descarga el artefacto **ImeiOCR-windows** → `ImeiOCR-windows.zip` → ejecuta `ImeiOCR.exe`.

Un tag `v2.0` publica además el zip como *Release*.

## Entrenar y medir en tu PC

```
pip install -r requirements.txt
python tools/evaluar.py samples                 # captchas reales etiquetados
python tools/evaluar.py --sintetico 300         # captchas sintéticos
python tools/entrenar.py 15000 C:\Windows\Fonts --comparar
```

Tus correcciones están en `%APPDATA%\ImeiOCR\dataset`. Si copias esos .png a `samples/`
y recompilas, el .exe sale con ellos aprendidos de fábrica (y sirven para validar el reentreno).

## Estructura

```
app/main.py       ventana (PySide6 + Chromium integrado), modo Auto
app/ocr.py        limpieza, segmentación guiada por la red, k-NN, Tesseract de respaldo
app/modelo.npz    red neuronal entrenada
tools/synth.py    generador de captchas sintéticos
tools/entrenar.py entrenamiento (solo numpy)
tools/evaluar.py  medición de precisión
fonts/            fuentes libres usadas para el entrenamiento
samples/          captchas reales etiquetados
```
