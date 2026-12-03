"""Prueba sin pantalla de los .sii del simulador inter/intrapulso: abrir, verdad, intrapulso,
preprocesado y conversión a WAV (el antiguo conversor .sii → .wav).

Uso: python tests/gui_smoke_sii.py [carpeta_capturas]
"""
import os
import sys
import tempfile
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")

import numpy as np  # noqa: E402
from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui.main_window import MainWindow  # noqa: E402

SII = r"C:\Users\cesareo\Desktop\pulpro\ficheros sii\SenalPulsada5.sii"
out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()
w._confirm_discard = lambda: True
w.open_mcm(SII)
app.processEvents()
assert w.prj is not None and len(w.prj.pdw) == 15861
sig = w.signal_file(ask=False)
print("señal:", sig.describe())
assert sig.fmt == "SII" and sig.NSeg == 15861
w.truth_layers()
names = [ly.name for ly in w.prj.ws.layers.values()]
print("capas:", names)
assert sum(n.startswith("Verdad") for n in names) == 4
w.grab().save(os.path.join(out, "sii_editor.png"))

# intrapulso de los primeros pulsos de cada emisor
from pulpro.gui.signal_dialogs import IntraDialog  # noqa: E402
from pulpro.io.sii import SiiFile  # noqa: E402
f = SiiFile(SII)
d = IntraDialog(w, w)
d.refresh_sources()
firsts = [int(np.flatnonzero(f.emisor == e)[0]) for e in range(len(f.bd))]
for raw in firsts:
    r = d._one(sig, raw)
    print(f"  pulso {raw + 1}: {f.describe_emitter(f.emisor[raw])} → {r.texto}")
d.results = {raw: d._one(sig, raw) for raw in firsts}
d.show()
d.show_pulse(firsts[1])
app.processEvents()
d.grab().save(os.path.join(out, "sii_intrapulso.png"))
d.close()

# preprocesado de la señal regenerada
from pulpro.gui.preproc_dialogs import IqExportDialog, PreprocDialog  # noqa: E402
p = PreprocDialog(w, w, SII)
p.fm.setValue(0)
p.unir.setValue(0.1)
p.seg_num.setValue(400)
p.show()
p.run()
app.processEvents()
print("preprocesado:", p.res.text())
assert len(p.pdw) == 400
p.grab().save(os.path.join(out, "sii_preprocesado.png"))
p.close()

# conversor .sii → .wav
e = IqExportDialog(w, sig)
e.fmt.setCurrentIndex(e.fmt.findData("wav"))
e.t1.setValue(0.02)                                # 20 ms (a 250 MHz son 20 MB)
e.estimate()
print("exportación:", e.est.text())
dst = os.path.join(tempfile.mkdtemp(), "SenalPulsada5.wav")
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (dst, ""))
e.run()
from scipy.io import wavfile  # noqa: E402
fs, x = wavfile.read(dst, mmap=True)
print("WAV:", fs, "Hz,", x.shape, os.path.getsize(dst), "bytes")
assert fs == 250_000_000 and x.shape[1] == 2
print("OK")
