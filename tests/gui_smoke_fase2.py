"""Prueba de humo de las ventanas de la fase 2. Uso: python tests/gui_smoke_fase2.py <carpeta_capturas>"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from pulpro.analysis.ecm import gen_ecm  # noqa: E402
from pulpro.core.pdw import PDWSet  # noqa: E402
from pulpro.core.project import Project  # noqa: E402
from pulpro.gui import main_window as mw  # noqa: E402
from pulpro.gui.ecm_dialogs import CoverPulseDialog, GroupsDialog, RgpoDialog  # noqa: E402
from pulpro.gui.result_dialogs import InterpulseDialog, ReportDialog, ScanDialog, report_html  # noqa: E402
from pulpro.gui.view_dialogs import ClusterDialog, DensityDialog, SortDialog  # noqa: E402
from pulpro.sim.synthetic import Emitter, generate  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)
QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: (k.get("text", "Capa"), True))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("AVISO:", a[2] if len(a) > 2 else a))

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
mw.apply_theme(app)
w = mw.MainWindow()
w.resize(1600, 1000)
w.show()


def shot(dlg, name):
    app.processEvents()
    dlg.resize(1300, 850)
    app.processEvents()
    dlg.grab().save(os.path.join(out, name))


def use_source(dlg, text):
    dlg.refresh_sources()
    i = next(i for i in range(dlg.source.count()) if text in dlg.source.itemText(i))
    dlg.source.setCurrentIndex(i)


# ---------------------------------------------------------------- escenario 1: scan + stagger
pdw, lab = generate([Emitter("Vigilancia", 1000.0, rf=9410, pw=1.2, pa=0.7, aoa=40, jitter_pct=0.3, scan_period=4e6),
                     Emitter("Stagger", [410.0, 530.0, 470.0], rf=9250, pw=0.8, pa=0.4, aoa=250, mop=2),
                     Emitter("Ágil", 1270.0, rf=9500, pw=2.0, pa=0.3, aoa=310, jitter_pct=0.5, rf_agile=150, mop=3)],
                    duration=24e6, seed=5)
keep = (lab != 0) | (pdw.get("pa") > 0.1)            # sensibilidad del receptor para el radar con scan
pdw = PDWSet({k: v[keep] for k, v in pdw.data.items()}, pdw.info, "sintético")
lab = lab[keep]
w.load_project_obj(Project(pdw), "escenario fase 2")
ws = w.prj.ws
for e in range(3):
    ws.new_static(["Vigilancia", "Stagger", "Ágil"][e], np.nonzero(lab == e)[0], make_current=False)
app.processEvents()

d = w.open_tool(InterpulseDialog)
use_source(d, "Capa: Stagger")
d.run_auto()
print("auto stagger:", {k: (r.tipo, [round(a, 1) for a, _ in r.levels()[:4]]) for k, r in d.results.items()})
assert d.results["PRI"].tipo == "STAGGER"
d._store()
use_source(d, "Capa: Ágil")
d.run_auto()
print("auto ágil:", {k: r.tipo for k, r in d.results.items()})
assert d.results["PF"].tipo == "RANDOM" and d.results["PRI"].tipo == "JITTER"
shot(d, "f2_automatico.png")
d.tabs.setCurrentIndex(1)
d.run_pri()
shot(d, "f2_interpulso.png")

d = w.open_tool(ScanDialog)
use_source(d, "Capa: Vigilancia")
d.detect()
d.run()
print("scan:", d.res.tipo, d.res.periodo, d.res.ancho_haz_grados)
assert d.res.tipo == "CIRCULAR" and abs(d.res.periodo - 4.0) < 0.05
d._store()
shot(d, "f2_scan_haces.png")
d.tabs.setCurrentIndex(2)
shot(d, "f2_scan_periodos.png")
d.tabs.setCurrentIndex(4)
shot(d, "f2_scan_formas.png")

d = w.open_tool(DensityDialog)
use_source(d, "RAW")
d.res.setValue(0.25)
d.run()
shot(d, "f2_densidad.png")

d = w.open_tool(SortDialog)
use_source(d, "RAW")
d.param.setCurrentIndex(d.param.findData("pf"))
d.run()
shot(d, "f2_ordenacion.png")

d = w.open_tool(ClusterDialog)
use_source(d, "RAW")
d.py.setCurrentIndex(d.py.findData("pf"))
d.mode.setCurrentIndex(1)
d.run()
print("cluster:", round(d.result.mx, 3), round(d.result.my, 1), d.result.idx.size)
d.next_cluster()
print("cluster 2:", round(d.result.mx, 3), round(d.result.my, 1), d.result.idx.size)
shot(d, "f2_cluster.png")
d.tabs.setCurrentIndex(1)
shot(d, "f2_cluster_2d.png")
d.tabs.setCurrentIndex(2)
shot(d, "f2_cluster_3d.png")
d._layer()

# ---------------------------------------------------------------- escenario 2: RGPO + grupos
toa = 500.0 * np.arange(1, 1201)
t2 = gen_ecm(toa, 10, 10, 20, 20, 30, 40)
t2 = np.concatenate([t2, 500.0 * np.arange(1201, 1301)])          # look-through al final
n = t2.size
rng = np.random.default_rng(1)
pdw2 = PDWSet({"toa": t2, "pa": 0.5 + rng.normal(0, .01, n), "pw": np.where(np.arange(n) % 2, 2.0, 1.0)[:n],
               "pf": 9400 + rng.normal(0, 1, n)}, {}, "sintético")
w.load_project_obj(Project(pdw2), "RGPO")
d = w.open_tool(RgpoDialog)
use_source(d, "RAW")
d.run()
d._frame(np.array([[4000, 9], [16000, 9], [16000, 31], [4000, 31]]), QtCore.Qt.NoModifier)   # un ciclo
print("RGPO:", d.lbl["acel"].text(), d.lbl["vel"].text(), d.lbl["dist"].text(), d.lbl["n"].text())
assert d.fit is not None
d._store()
shot(d, "f2_rgpo.png")
d.tabs.setCurrentIndex(1)
shot(d, "f2_rgpo_graficas.png")

d = w.open_tool(GroupsDialog)
use_source(d, "RAW")
d.win.setValue(30)
d.run()
print("grupos:", len(d.groups), d.res_lbl.text()[:120])
d._layer_extract()
d.tabs.setCurrentIndex(1)
shot(d, "f2_grupos.png")

d = w.open_tool(CoverPulseDialog)
use_source(d, "RAW")
d.load()
d.pri.setValue(500.0)
shot(d, "f2_cover_raster.png")
for t in (1, 2, 3, 4):
    d.tabs.setCurrentIndex(t)
    app.processEvents()
d.tabs.setCurrentIndex(1)
shot(d, "f2_cover_evolucion.png")
d._store()

html = report_html(w.prj)
assert "RGPO" in html and "Cover pulse" in html
rd = ReportDialog(w, w)
shot(rd, "f2_informe.png")
print("capas:", [(l.name, w.prj.ws.indices(l.id).size) for l in w.prj.ws.ordered()][:8])
print("OK")
w.prj.ws._undo.clear()
w.close()
