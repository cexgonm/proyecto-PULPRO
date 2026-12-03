"""Prueba sin pantalla de la ventana de análisis interpulso frente a la pantalla original (appinter).

Comprueba: % de eliminación de espúreos = 1 al abrir, «Realimentar», «Recalcular DTOAs», la tabla de
niveles con % y desviación, y las fuentes con varias capas.

Uso: python tests/gui_smoke_interpulso.py [carpeta_capturas]
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtCore, QtWidgets  # noqa: E402
import numpy as np  # noqa: E402

from pulpro.core.pdw import PDWSet  # noqa: E402
from pulpro.core.project import Project  # noqa: E402
from pulpro.gui import main_window as mw  # noqa: E402
from pulpro.gui.result_dialogs import InterpulseDialog  # noqa: E402
from pulpro.sim.synthetic import Emitter, generate  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
mw.apply_theme(app)
w = mw.MainWindow()
w.resize(1600, 1000)
w.show()

pdw, lab = generate([Emitter("Fija", 1000.0, rf=9410, pw=1.2, pa=0.7, aoa=40),
                     Emitter("Stagger", [410.0, 530.0, 470.0], rf=9250, pw=0.8, pa=0.4, aoa=250),
                     Emitter("Ágil", 1270.0, rf=9500, pw=2.0, pa=0.3, aoa=310, jitter_pct=0.5)],
                    duration=6e6, seed=3)
w.load_project_obj(Project(PDWSet(pdw.data, pdw.info, "sintético")), "interpulso")
ws = w.prj.ws
ids = [ws.new_static(n, np.nonzero(lab == e)[0], make_current=False).id
       for e, n in enumerate(("Fija", "Stagger", "Ágil"))]
app.processEvents()

d = w.open_tool(InterpulseDialog)
d.tabs.setCurrentIndex(1)
for f in (d.pr, d.pw_, d.pf_):                                  # valores de appinter.fig
    assert f["esp"].value() == 1.0, f["esp"].value()
    assert f["detMm"].text().startswith("Realimentar")
assert d.rec_dtoa.isChecked()


def use(text):
    d.refresh_sources()
    i = next(i for i in range(d.source.count()) if text in d.source.itemText(i))
    d.source.setCurrentIndex(i)
    return d.indices()


use("Capa: Stagger")
d.run_pri()
txt = d.int_txt.toPlainText()
print(txt)
lv = sorted(round(a) for a, _ in d.results["PRI"].levels())
assert "PRIs detectados: 3" in txt and "std" in txt, txt
assert lv == [410, 470, 530], lv
# Sin recalcular: las DTOA de la captura completa (con los otros emisores intercalados) son menores.
d.rec_dtoa.setChecked(False)
d.run_pri()
lv2 = [a for a, _ in d.results["PRI"].levels()]
print("sin recalcular DTOAs:", [round(a, 1) for a in lv2[:6]])
assert sorted(round(a) for a in lv2) != lv and min(lv2) < 100
d.rec_dtoa.setChecked(True)
d.run_pri()
app.processEvents()
d.resize(1300, 850)
app.processEvents()
d.grab().save(os.path.join(out, "interpulso_appinter.png"))

# Varias capas: las marcadas en el panel y todas las visibles.
t = w.layers.table
t.clearSelection()
for r in range(t.rowCount()):
    if w.layers.layer_id_at(r) in (ids[1], ids[2]):
        t.selectionModel().select(t.model().index(r, 0),
                                  QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
n_marc = use("Capas marcadas").size
n_vis = use("Capas visibles").size
print("capas marcadas:", n_marc, " visibles:", n_vis)
assert n_marc == int(np.sum((lab == 1) | (lab == 2)))
assert n_vis == len(pdw)
d.run_auto()
assert d.results["PRI"].levels()
print("OK")
