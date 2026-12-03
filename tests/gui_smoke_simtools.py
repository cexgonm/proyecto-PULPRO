"""Prueba sin pantalla de los simuladores intrapulso y de scan y del menú Análisis señales LPI.

Uso: python tests/gui_smoke_simtools.py [carpeta_capturas]
"""
import os
import sys
import tempfile
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")

from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui.main_window import MainWindow  # noqa: E402
from pulpro.gui.simtools_dialogs import IntraSimDialog, ScanSimDialog  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()
top = {a.text().replace("&", ""): a for a in w.menuBar().actions()}
assert "Análisis señales LPI" in top, list(top)


def items(name):
    return [a for a in top[name].menu().actions() if a.text()]


lpi = [a.text() for a in items("Análisis señales LPI")]
sim = [a.text() for a in items("Simulación")]
ana = [a.text() for a in items("Análisis")]
print("LPI:", lpi)
print("Simulación:", sim)
assert lpi == ["Simulador CW…", "Análisis CW…", "Visor NG-CDW…"]
assert any("intrapulso…" in t for t in sim) and any("scan de antena" in t for t in sim)
assert not any("continua" in t.lower() for t in sim + ana)

# ---- simulador intrapulso
d = IntraSimDialog(w, w)
d.show()
d.tipo.setCurrentIndex(1)                          # chirp
d.bw.setValue(10)
d.sim.setCurrentIndex(0)
d.pw.setValue(10)
d.bord.setValue(1)
d.seed.setValue(7)
d.simulate()
app.processEvents()
d.grab().save(os.path.join(out, "sim_intra_senal.png"))
d.analyze()
app.processEvents()
print("intrapulso chirp /:", d.res.toPlainText().splitlines()[0])
assert "Frec /" in d.res.toPlainText()
d.grab().save(os.path.join(out, "sim_intra_analisis.png"))
d.tipo.setCurrentIndex(5)                          # Barker
d.nniv.setText("13")
d.simulate()
d.analyze()
print("intrapulso Barker 13:", d.res.toPlainText().splitlines()[0])
assert "Barker 13" in d.res.toPlainText()
d.test_all()
app.processEvents()
print("todas:", [d.table.item(i, 3).text() for i in range(d.table.rowCount())])
d.grab().save(os.path.join(out, "sim_intra_todas.png"))

# ---- simulador de scan
s = ScanSimDialog(w, w)
s.show()
s.drx.setValue(20)
s.dur.setValue(10)
s.execute(animate=False)
app.processEvents()
s.grab().save(os.path.join(out, "sim_scan.png"))
print(s.res.toPlainText())
s.analyze()
app.processEvents()
print(s.res.toPlainText())
assert "SECTORIAL" in s.res.toPlainText().split("Tipo estimado")[1]
s.grab().save(os.path.join(out, "sim_scan_analisis.png"))
s.execute(animate=True)
for _ in range(5):
    s._frame()
s.abort()
s.test_all()
app.processEvents()
print(s.res.toPlainText().splitlines()[0])
s.grab().save(os.path.join(out, "sim_scan_clasificador.png"))
w._confirm_discard = lambda: True
s.open_editor()
app.processEvents()
assert w.prj is not None and len(w.prj.pdw) > 100
print("editor:", len(w.prj.pdw), "pulsos")

# ---- análisis CW desde el menú nuevo
act = {a.text(): a for a in items("Análisis señales LPI")}
from pulpro.gui import cw_dialogs  # noqa: E402
opened = []
cw_dialogs.CwSimDialog.exec = lambda self: opened.append("sim")
act["Simulador CW…"].trigger()
assert opened == ["sim"]
act["Análisis CW…"].trigger()
app.processEvents()
assert any(isinstance(t, cw_dialogs.CwDialog) for t in app.topLevelWidgets())
print("OK")
