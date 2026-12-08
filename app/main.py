"""IMEI Colombia · Rellenar código
Ventana que abre https://www.imeicolombia.com.co/ y, al pulsar
«Rellenar código», lee el captcha con OCR, lo escribe en el campo
y lo copia al portapapeles.
"""
import base64, json, os, sys, threading, time

import cv2
import numpy as np
from PySide6.QtCore import QObject, QRect, QSettings, Qt, QTimer, QUrl, Signal
from PySide6.QtGui import QIcon, QImage, QKeySequence, QShortcut
from PySide6.QtWebEngineCore import QWebEnginePage, QWebEngineProfile
from PySide6.QtWebEngineWidgets import QWebEngineView
from PySide6.QtWidgets import (QApplication, QFrame, QHBoxLayout,
                               QLabel, QLineEdit, QMainWindow,
                               QPushButton, QVBoxLayout, QWidget)

import ocr

URL = os.environ.get("IMEIOCR_URL", "https://www.imeicolombia.com.co/")
APP = "ImeiOCR"


def res_dir():
    return getattr(sys, "_MEIPASS", os.path.dirname(os.path.abspath(__file__)))


def exe_dir():
    return os.path.dirname(sys.executable) if getattr(sys, "frozen", False) \
        else os.path.dirname(os.path.abspath(__file__))


def data_dir():
    base = os.environ.get("APPDATA") or os.path.expanduser("~")
    d = os.path.join(base, APP)
    os.makedirs(d, exist_ok=True)
    return d


# ------------------------------------------------------------------ JS
# Busca el captcha, lo marca y devuelve su imagen (data URL) y posición en UNA llamada.
GRAB_JS = r"""
(function(){
  function vis(e){const r=e.getBoundingClientRect();
    return r.width>40&&r.height>15&&getComputedStyle(e).visibility!=='hidden';}
  let best=document.querySelector('[data-imeiocr="img"]');
  if(!best||!best.isConnected||!vis(best)){
    const els=[...document.querySelectorAll('img,canvas,svg,div[style*="background"]')].filter(vis);
    const label=[...document.querySelectorAll('label,span,p,div,h1,h2,h3,h4,h5,h6,strong,b')]
       .find(e=>/verificaci[oó]n de seguridad|captcha/i.test(e.textContent)&&e.children.length<3);
    const lr=label?label.getBoundingClientRect():null;
    let bs=-1; best=null;
    for(const e of els){
      const r=e.getBoundingClientRect(), ar=r.width/r.height; let s=0;
      const cls=(e.className&&e.className.baseVal!==undefined)?e.className.baseVal:(e.className||'');
      const meta=[e.src||'',e.id||'',cls,e.alt||'',e.getAttribute('style')||''].join(' ');
      if(/captcha|kaptcha|verif|seguridad|codigo|code/i.test(meta)) s+=5;
      if(ar>1.8&&ar<6) s+=2;
      if(r.width>=90&&r.width<=450) s+=1;
      if(lr){const d=Math.abs(r.top-lr.bottom)+Math.abs(r.left-lr.left)*0.3; s+=Math.max(0,4-d/60);}
      if(e.tagName==='CANVAS') s+=1;
      if(s>bs){bs=s;best=e;}
    }
    document.querySelectorAll('[data-imeiocr]').forEach(e=>e.removeAttribute('data-imeiocr'));
    if(!best||bs<3) return JSON.stringify({found:false});
    best.setAttribute('data-imeiocr','img');
  }
  const e=best; let data=null;
  try{
    if(e.tagName==='CANVAS') data=e.toDataURL('image/png');
    else if(e.tagName==='IMG'&&e.complete&&e.naturalWidth){
      const c=document.createElement('canvas'); c.width=e.naturalWidth; c.height=e.naturalHeight;
      const x=c.getContext('2d'); x.fillStyle='#fff'; x.fillRect(0,0,c.width,c.height);
      x.drawImage(e,0,0); data=c.toDataURL('image/png');
    }
  }catch(err){data=null;}
  let r=e.getBoundingClientRect();
  const inView=r.top>=0&&r.bottom<=innerHeight&&r.left>=0&&r.right<=innerWidth;
  if(!data&&!inView){ e.scrollIntoView({block:'center'}); r=e.getBoundingClientRect(); }
  let sig='';
  if(e.tagName==='IMG'){const u=e.currentSrc||e.src||''; sig=u.length+':'+u.slice(-120)+'|'+e.complete+'|'+e.naturalWidth;}
  else if(e.tagName==='CANVAS'&&data) sig=data.length+':'+data.slice(-80);
  else sig=e.getAttribute('style')||'';
  return JSON.stringify({found:true,x:r.left,y:r.top,w:r.width,h:r.height,data:data,sig:sig,
                         scrolled:!data&&!inView});
})()
"""

# Firma barata del captcha actual (para el modo automático).
SIG_JS = r"""
(function(){
  const e=document.querySelector('[data-imeiocr="img"]');
  if(!e||!e.isConnected) return '';
  if(e.tagName==='IMG'){const u=e.currentSrc||e.src||''; return u.length+':'+u.slice(-120)+'|'+e.complete+'|'+e.naturalWidth;}
  if(e.tagName==='CANVAS'){ try{const d=e.toDataURL(); return d.length+':'+d.slice(-80);}catch(x){return '';} }
  return e.getAttribute('style')||'';
})()
"""

FILL_JS = r"""
(function(code){
  const cap=document.querySelector('[data-imeiocr="img"]');
  const ins=[...document.querySelectorAll('input')].filter(i=>
     !['hidden','checkbox','radio','submit','button','file'].includes(i.type)&&i.offsetParent!==null);
  let t=ins.find(i=>/captcha|caracter|c[oó]digo|verific|seguridad/i.test(
     [i.name,i.id,i.placeholder,i.getAttribute('aria-label'),i.getAttribute('formcontrolname')].join(' ')));
  if(!t&&cap) t=ins.find(i=>cap.compareDocumentPosition(i)&Node.DOCUMENT_POSITION_FOLLOWING);
  if(!t) return 'noinput';
  const setter=Object.getOwnPropertyDescriptor(HTMLInputElement.prototype,'value').set;
  t.focus(); setter.call(t,code);
  ['input','change','keyup'].forEach(n=>t.dispatchEvent(new Event(n,{bubbles:true})));
  t.style.transition='box-shadow .3s'; t.style.boxShadow='0 0 0 3px #22d3ee';
  setTimeout(()=>t.style.boxShadow='',900);
  return 'ok';
})(%s)
"""

STYLE = """
QMainWindow { background:#0f1530; }
#bar { background:#141b3a; border-top:1px solid #262f5a; }
QPushButton { border:none; border-radius:22px; padding:10px 22px;
              font:600 11pt 'Segoe UI'; color:white; }
#exit { background:#2a3256; }  #exit:hover { background:#353f6b; }
#fill { background:#e6007e; padding:10px 28px; }
#fill:hover { background:#ff1a95; }  #fill:disabled { background:#7a2a55; color:#ddd; }
#ok { background:#0e7490; border-radius:18px; padding:8px 16px; font-size:10pt; }
#ok:hover { background:#0891b2; }
#ok:checked { background:#16a34a; }
QLineEdit { background:#0b1026; color:#f8fafc; border:1px solid #2f3a6b; border-radius:10px;
            padding:7px 10px; font:700 15pt 'Consolas'; letter-spacing:4px; }
QLineEdit:focus { border-color:#22d3ee; }
#brand { color:#94a3c8; font:10pt 'Segoe UI'; }
#brand b { color:white; }
#status { color:#94a3c8; font:9pt 'Segoe UI'; }
"""


class Bridge(QObject):
    solved = Signal(str, object)
    failed = Signal(str)
    learned = Signal(str, int)


class Window(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("IMEI Colombia · Rellenar código")
        self.resize(1280, 820)
        self.settings = QSettings(APP, APP)
        self.last_img = None
        self.busy = False

        self.lock = threading.Lock()
        self.rec = ocr.Recognizer(os.path.join(res_dir(), "modelo.npz"),
                                  os.path.join(data_dir(), "dataset"),
                                  os.path.join(res_dir(), "samples"))
        self.has_tess = self.setup_tesseract()

        # navegador con perfil persistente (cookies, caché)
        prof = QWebEngineProfile(APP, QApplication.instance())
        prof.setPersistentStoragePath(os.path.join(data_dir(), "web"))
        prof.setCachePath(os.path.join(data_dir(), "cache"))
        self.view = QWebEngineView()
        self.view.setPage(QWebEnginePage(prof, self.view))
        self.view.load(QUrl(URL))

        # barra inferior
        bar = QFrame(objectName="bar"); bar.setFixedHeight(78)
        hl = QHBoxLayout(bar); hl.setContentsMargins(18, 12, 18, 12); hl.setSpacing(12)
        b_exit = QPushButton("⎋  Salir", objectName="exit"); b_exit.clicked.connect(self.close)
        b_home = QPushButton("⟳  Inicio", objectName="exit"); b_home.clicked.connect(lambda: self.view.load(QUrl(URL)))
        brand = QLabel("by <b>Portaware</b>", objectName="brand")
        self.status = QLabel("Pulsa «Rellenar código» (F2) cuando veas el captcha.", objectName="status")
        self.code = QLineEdit(); self.code.setMaxLength(5); self.code.setFixedWidth(150)
        self.code.setPlaceholderText("·····"); self.code.setAlignment(Qt.AlignCenter)
        self.code.setToolTip("Si el OCR se equivoca, corrígelo aquí y pulsa ✓ (o Enter): "
                             "se rellena de nuevo y la app aprende de tu corrección.")
        self.code.returnPressed.connect(self.confirm)
        b_ok = QPushButton("✓ Corregir y aprender", objectName="ok"); b_ok.clicked.connect(self.confirm)
        self.b_fill = QPushButton("✎  Rellenar código", objectName="fill")
        self.b_fill.clicked.connect(lambda: self.fill())
        self.b_auto = QPushButton("⚡ Auto: NO", objectName="ok"); self.b_auto.setCheckable(True)
        self.b_auto.setToolTip("Rellena solo cada vez que aparece un captcha nuevo (también al recargarlo).")
        self.b_auto.toggled.connect(self.toggle_auto)
        self.poll = QTimer(self); self.poll.setInterval(600); self.poll.timeout.connect(self._poll)
        self.last_sig = None

        hl.addWidget(b_exit); hl.addWidget(b_home); hl.addSpacing(10)
        col = QVBoxLayout(); col.setSpacing(2); col.addWidget(brand); col.addWidget(self.status)
        hl.addLayout(col, 1)
        hl.addWidget(self.b_auto); hl.addWidget(self.code); hl.addWidget(b_ok); hl.addWidget(self.b_fill)

        root = QWidget(); vl = QVBoxLayout(root); vl.setContentsMargins(0, 0, 0, 0); vl.setSpacing(0)
        vl.addWidget(self.view, 1); vl.addWidget(bar)
        self.setCentralWidget(root)
        self.setStyleSheet(STYLE)

        QShortcut(QKeySequence("F2"), self, activated=lambda: self.fill())
        self.bridge = Bridge()
        self.bridge.solved.connect(self.on_solved)
        self.bridge.failed.connect(self.on_failed)
        self.bridge.learned.connect(self.on_learned)
        self.view.loadFinished.connect(lambda ok: setattr(self, "last_sig", None))
        if self.settings.value("auto", False) in (True, "true"):
            self.b_auto.setChecked(True)
        self.say(f"Listo · {self.rec.n_samples} captchas aprendidos · F2 = rellenar")

    # ------------------------------------------------------------ util
    def say(self, txt):
        self.status.setText(txt)

    def setup_tesseract(self):
        """Tesseract ya es opcional: solo se usa si alguna letra queda dudosa."""
        path = self.settings.value("tesseract") or ""
        if not (path and os.path.isfile(path)):
            path = ocr.find_tesseract(exe_dir()) or ""
        if path and ocr.pytesseract:
            ocr.pytesseract.pytesseract.tesseract_cmd = path
            self.settings.setValue("tesseract", path)
            return True
        return False

    # ------------------------------------------------------- rellenar
    def fill(self, auto=False):
        if self.busy:
            return
        self.auto_run = auto
        self.busy = True; self.b_fill.setEnabled(False)
        self.t_start = time.perf_counter()
        self.say("Leyendo el captcha…")
        self.view.page().runJavaScript(GRAB_JS, 0, self._grabbed)

    def _grabbed(self, res):
        try:
            info = json.loads(res or "{}")
        except Exception:
            info = {}
        if not info.get("found"):
            return self.on_failed("No encontré el captcha en esta página. "
                                  "Ve a «Consultar IMEI» y vuelve a intentarlo.")
        self.last_sig = info.get("sig") or self.last_sig
        img = decode_data_url(info["data"]) if info.get("data") else None
        if img is None:
            # sin acceso directo a los píxeles: captura de pantalla de la zona
            delay = 150 if info.get("scrolled") else 0
            return QTimer.singleShot(delay, lambda: self._screen_grab(info))
        self._start_ocr(img)

    def _screen_grab(self, info):
        z = self.view.zoomFactor()
        r = QRect(int(info["x"] * z), int(info["y"] * z), int(info["w"] * z), int(info["h"] * z))
        img = qimage_to_bgr(self.view.grab(r).toImage())
        if img is None or img.size == 0:
            return self.on_failed("No pude capturar la imagen del captcha.")
        self._start_ocr(img)

    def _start_ocr(self, img):
        self.last_img = img
        threading.Thread(target=self._ocr, args=(img,), daemon=True).start()

    def _ocr(self, img):
        try:
            with self.lock:
                code, detail = ocr.solve(img, self.rec, use_tesseract=self.has_tess)
            self.bridge.solved.emit(code, detail)
        except Exception as e:  # pragma: no cover
            self.bridge.failed.emit(f"Error de OCR: {e}")

    def on_solved(self, code, detail):
        self.busy = False; self.b_fill.setEnabled(True)
        self.code.setText(code)
        secs = time.perf_counter() - self.t_start
        conf = detail.get("conf") or [0]
        self.put(code, f"«{code}» rellenado y copiado · {secs:.2f} s · confianza {100*min(conf):.0f} %")
        if "?" in code or min(conf) < 0.6:
            self.code.setFocus(); self.code.selectAll()

    def put(self, code, msg=None):
        QApplication.clipboard().setText(code)
        msg = msg or f"«{code}» rellenado y copiado."
        self.view.page().runJavaScript(FILL_JS % json.dumps(code), 0,
            lambda r: self.say(msg + "  ·  ¿Mal? corrígelo a la derecha y pulsa ✓")
            if r == "ok" else self.say(f"«{code}» copiado (no hallé el campo: pégalo con Ctrl+V)."))

    def on_failed(self, msg):
        self.busy = False; self.b_fill.setEnabled(True)
        self.say("Modo automático: esperando a que aparezca un captcha…" if getattr(self, "auto_run", False) else msg)

    # ------------------------------------------------- entrenamiento
    def confirm(self):
        code = self.code.text().strip().upper()
        if len(code) != ocr.N_CHARS or self.last_img is None:
            return self.say("Escribe los 5 caracteres correctos del último captcha.")
        self.put(code, f"«{code}» rellenado y copiado. Aprendiendo…")
        img = self.last_img
        def work():
            with self.lock:
                self.rec.add(img, code)
            self.bridge.learned.emit(code, self.rec.n_samples)
        threading.Thread(target=work, daemon=True).start()

    def on_learned(self, code, n):
        self.say(f"Aprendido «{code}» · {n} captchas en el entrenamiento.")

    # ------------------------------------------------- modo automático
    def toggle_auto(self, on):
        self.settings.setValue("auto", bool(on))
        self.b_auto.setText("⚡ Auto: SÍ" if on else "⚡ Auto: NO")
        self.last_sig = None
        (self.poll.start if on else self.poll.stop)()

    def _poll(self):
        if self.busy:
            return
        self.view.page().runJavaScript(SIG_JS, 0, self._check_sig)

    def _check_sig(self, sig):
        if sig == self.last_sig:
            return
        if sig and ("|false|" in sig or sig.endswith("|0")):
            return  # la imagen aún está cargando
        self.last_sig = sig
        self.fill(auto=True)


def decode_data_url(url):
    try:
        raw = base64.b64decode(url.split(",", 1)[1])
        img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is None:
            return None
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        elif img.shape[2] == 4:  # transparencia sobre blanco
            a = img[..., 3:4].astype(np.float32) / 255
            img = (img[..., :3] * a + 255 * (1 - a)).astype(np.uint8)
        return img
    except Exception:
        return None


def qimage_to_bgr(qimg):
    qimg = qimg.convertToFormat(QImage.Format_RGB888)
    w, h, bpl = qimg.width(), qimg.height(), qimg.bytesPerLine()
    if w == 0 or h == 0:
        return None
    arr = np.frombuffer(qimg.constBits(), np.uint8, count=h * bpl).reshape(h, bpl)[:, :w * 3]
    return cv2.cvtColor(arr.reshape(h, w, 3).copy(), cv2.COLOR_RGB2BGR)


def main():
    app = QApplication(sys.argv)
    app.setApplicationName(APP)
    ico = os.path.join(res_dir(), "icon.ico")
    if os.path.isfile(ico):
        app.setWindowIcon(QIcon(ico))
    w = Window(); w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
