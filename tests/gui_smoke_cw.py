"""Prueba sin pantalla de onda continua: simulador → análisis con las cinco operaciones.

Uso: python tests/gui_smoke_cw.py [carpeta_capturas]
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui.cw_dialogs import CwDialog, CwSimDialog  # noqa: E402
from pulpro.gui.main_window import MainWindow  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.show()
d = CwSimDialog(w, w)
d.bb.setCurrentIndex(d.bb.findData(2))          # triángulo → FMCW
d.fbb.setValue(500)
d.idx.setValue(200e3)
d.dur.setValue(0.05)
d.path.setText(os.path.join(tempfile.mkdtemp(), "fmcw.sigmf-data"))
d.open_after.setChecked(False)
d.show()
app.processEvents()
d.grab().save(os.path.join(out, "cw_simulador.png"))
d.run()
a = CwDialog(w, w, d.path.text())
a.resize(1250, 860)
a.show()
for op in range(5):
    a.op.setCurrentIndex(op)
    a.process()
    app.processEvents()
    a.grab().save(os.path.join(out, f"cw_op{op}.png"))
    print(a.op.currentText(), "→", a.p_f.getPlotItem().titleLabel.text)
print("resumen:", a.res.text())
assert "FM" in a.res.text()
cnt = r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_continua.cnt"
if os.path.isfile(cnt):
    a.load(cnt)
    a.op.setCurrentIndex(2)
    a.process()
    app.processEvents()
    a.grab().save(os.path.join(out, "cw_cnt_original.png"))
    print(".cnt original:", a.res.text())
print("OK")
