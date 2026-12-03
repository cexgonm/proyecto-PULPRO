"""Prueba sin pantalla del simulador: escenario de ejemplo → NG-PDW → abrir con capas por emisor.

Uso: python tests/gui_smoke_sim.py [carpeta_capturas]
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui.main_window import MainWindow  # noqa: E402
from pulpro.gui.sim_dialogs import EmitterDialog, SimDialog  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()
w._confirm_discard = lambda: True
assert "Si&mulación" in [a.text() for a in w.menuBar().actions()]

d = SimDialog(w, w)
d.dur.setValue(30)
d.f_csv.setChecked(True)
d.out.setText(os.path.join(tempfile.mkdtemp(), "ejemplo"))
d.show()
app.processEvents()
d.grab().save(os.path.join(out, "simulador.png"))
e = EmitterDialog(d.sc.emisores[0], d)
e.show()
app.processEvents()
e.grab().save(os.path.join(out, "simulador_emisor.png"))
e.close()
d.run()
print("resultado:", d.res.text())
assert w.prj is not None
names = [lay.name for lay in w.prj.ws.layers.values()]
print("capas:", names)
assert sum(n.startswith("Verdad · ") for n in names) == 4
app.processEvents()
w.grab().save(os.path.join(out, "simulacion_capas.png"))
# ---- fase 3b: misma ventana con señal I/Q segmentada
d.dur.setValue(0.2)
d.f_csv.setChecked(False)
d.sig_box.setChecked(True)
d.s_rf.setValue(9400)
d.s_seg.setValue(30)
d.out.setText(os.path.join(tempfile.mkdtemp(), "con_senal"))
app.processEvents()
d.grab().save(os.path.join(out, "simulador_senal.png"))
d.run()
print("con señal:", d.res.text())
sig = w.signal_file(ask=False)
print("señal:", sig.describe())
assert sig.fmt == "NG-PDW" and sig.has("I") and sig.has("Q")
from pulpro.gui.signal_dialogs import IntraDialog  # noqa: E402
w.open_tool(IntraDialog)
app.processEvents()
for tl in app.topLevelWidgets():
    if isinstance(tl, IntraDialog):
        tl.grab().save(os.path.join(out, "intrapulso_simulado.png"))
# ---- fase 3c: exportar la señal simulada a SigMF
from pulpro.gui.preproc_dialogs import IqExportDialog  # noqa: E402
e = IqExportDialog(w, sig)
e.fmt.setCurrentIndex(e.fmt.findData("sigmf"))
e.estimate()
print("exportación:", e.est.text())
e.show()
app.processEvents()
e.grab().save(os.path.join(out, "exportar_iq.png"))
dst = os.path.join(tempfile.mkdtemp(), "exportada.sigmf-data")
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (dst, ""))
e.run()
assert os.path.isfile(dst) and os.path.isfile(dst.replace("-data", "-meta"))
print("SigMF:", os.path.getsize(dst), "bytes")
print("OK")
