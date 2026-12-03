"""Prueba sin pantalla de NG-CDW en «Análisis señales LPI»: simulador CW con verdad, extracción desde
el análisis CW, visor NG-CDW (ley tiempo-frecuencia, parámetros, tabla, señal, comparación, CSV).

Uso: python tests/gui_smoke_cdw.py [carpeta_capturas]
"""
import os
import sys
import tempfile
import warnings

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
warnings.simplefilter("ignore")

from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui.cdw_dialogs import CdwExtractDialog, CdwViewer  # noqa: E402
from pulpro.gui.cw_dialogs import CwDialog, CwSimDialog  # noqa: E402
from pulpro.gui.main_window import MainWindow  # noqa: E402
from pulpro.io.ngcdw import read_ngcdw  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()

# ---- simulador CW con verdad NG-CDW (FMCW triangular)
d = CwSimDialog(w, w)
d.fs.setValue(2.0)
d.dur.setValue(0.03)
d.pc.setValue(0.0)
d.bb.setCurrentIndex(d.bb.findData(2))
d.fbb.setValue(2000)
d.mod.setCurrentIndex(d.mod.findData("FM"))
d.idx.setValue(400e3)
d.snr.setValue(15)
assert d.truth.isEnabled()
sim = os.path.join(out, "fmcw_tri.sigmf-data")
d.path.setText(sim)
d.open_after.setChecked(False)
d.run()
truth = os.path.join(out, "fmcw_tri_verdad.ngcdw")
assert os.path.isfile(truth), "no se ha grabado la verdad"
d2 = CwSimDialog(w, w)
d2.mod.setCurrentIndex(d2.mod.findData("AM"))
assert not d2.truth.isEnabled()

# ---- extracción desde el análisis CW
cw = CwDialog(w, w, sim)
cw.show()
ex = CdwExtractDialog(cw)
ex.scope.setCurrentIndex(1)                                   # grabación completa
ex.out.setText(os.path.join(out, "fmcw_tri.ngcdw"))
ex.run()
assert ex.result is not None and len(ex.result) > 100, ex.result
print("extraídos:", ex.result.describe())
r = read_ngcdw(ex.path_out)
assert r.meta["signal_file"] == "fmcw_tri.sigmf-data" and r.info["perfiles"] == "C"

# ---- visor
v = CdwViewer(w, w, ex.path_out)
v.show()
app.processEvents()
assert v.buttons["Abrir la señal"].isEnabled()
v.table.selectRow(10)
app.processEvents()
assert "Evento 11" in v.res.text(), v.res.text()
for k in range(v.par.count()):
    v.par.setCurrentIndex(k)
v.hist.setChecked(True)
v.par.setCurrentIndex(v.par.findData("slope"))
app.processEvents()
v.grab().save(os.path.join(out, "visor_ngcdw.png"))
v.hist.setChecked(False)
cws = lambda: [x for x in app.topLevelWidgets() if isinstance(x, CwDialog)]
k0 = len(cws())
v.open_signal()
new = [x for x in cws() if x is not cw and x.sig is not None and x.op.currentIndex() == 2]
assert len(cws()) == k0 + 1 and new, "no se ha abierto la señal del evento"
new[0].grab().save(os.path.join(out, "senal_del_evento.png"))
from pulpro.analysis.cdw import compare  # noqa: E402
m = compare(v.cdw, read_ngcdw(truth))
print("frente a la verdad:", m.text())
assert m.forma_ok == 1.0 and m.emparejados >= 0.95 * m.n_ref
from pulpro.io.ngcdw import to_csv  # noqa: E402
to_csv(v.cdw, os.path.join(out, "fmcw_tri.csv"))

# ---- la ventana principal abre un .ngcdw en el visor
n_viewers = lambda: sum(isinstance(x, CdwViewer) for x in app.topLevelWidgets())
k0 = n_viewers()
w.open_mcm(ex.path_out)
app.processEvents()
assert n_viewers() == k0 + 1, (k0, n_viewers())
print("OK")
