"""Prueba de humo de la interfaz (sin pantalla). Uso: python tests/gui_smoke.py <carpeta_capturas>

Ejercita el flujo de trabajo completo con el escenario sintético y guarda
capturas de las ventanas para revisarlas.
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np  # noqa: E402
from PySide6 import QtCore, QtWidgets  # noqa: E402

from pulpro.gui import main_window as mw  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
os.makedirs(out, exist_ok=True)

# Respuestas automáticas a los diálogos modales.
QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: (k.get("text", "Capa"), True))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("AVISO:", a[2] if len(a) > 2 else a))

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
mw.apply_theme(app)
w = mw.MainWindow()
w.resize(1700, 1000)
w.show()
w.open_demo()                                   # grabación real de demostración
app.processEvents()
assert w.prj is not None and len(w.prj.pdw) == 9214, "no se abre la grabación de demostración"
w.open_synthetic()                              # escenario sintético con giro de antena
app.processEvents()
assert w.prj.pdw.source == "sintético"
from pulpro.core.project import Project  # noqa: E402
from pulpro.sim.synthetic import demo_scenario  # noqa: E402
w.load_project_obj(Project(demo_scenario()[0]), "escenario sintético")   # 0,4 s, verdad PRI
app.processEvents()
prj = w.prj
assert len(prj.pdw) > 1000

# Selección por región en la gráfica de PF (índice 3): banda de 9580-9620 MHz.
pf_plot = w.plots.y_params.index("pf")
toa = prj.pdw.get("toa")
poly = np.array([[toa.min() - 1, 9580], [toa.max() + 1, 9580], [toa.max() + 1, 9620], [toa.min() - 1, 9620]])
w.plots._on_region(pf_plot, poly, QtCore.Qt.NoModifier)
app.processEvents()
print("seleccionados por PF:", w.selection.size)
w.on_layer_action("desde_sel")
app.processEvents()
assert len(prj.ws.user_layers()) == 1

# Lazo en DTOA (triángulo) para comprobar el polígono libre.
dt_plot = w.plots.y_params.index("dtoa")
w.plots._on_region(dt_plot, np.array([[0, 0], [toa.max(), 0], [toa.max(), 2000]]), QtCore.Qt.ShiftModifier)
print("selección con lazo:", w.selection.size)
w.set_selection(np.empty(0, dtype=np.int64))

# Cálculo de PRI sobre el residual con CDIF y creación de capas.
w.open_pri()
dlg = w._pri_dlg
res_label = next(i for i in range(dlg.source.count()) if dlg.source.itemText(i).startswith("Capa: Residual"))
dlg.source.setCurrentIndex(res_label)
dlg.alg.setCurrentIndex(dlg.alg.findData("cdif"))
dlg.run()
app.processEvents()
print("CDIF residual:", [(round(c.pri, 2), c.n_pulses) for c in dlg.result.candidates])
dlg.table.selectRow(0)
dlg._create_layers()
dlg.table.clearSelection()
app.processEvents()
dlg.grab().save(os.path.join(out, "pri_resultado.png"))
dlg.compare_all()
app.processEvents()
dlg.grab().save(os.path.join(out, "pri_comparativa.png"))
dlg.tabs.setCurrentIndex(0)
dlg.alg.setCurrentIndex(dlg.alg.findData("pri_transform"))
dlg.run()
dlg._draw_spectrum()
app.processEvents()
dlg.grab().save(os.path.join(out, "pri_transform.png"))

# Haz y modo en el Signal Explorer.
ids = [l.id for l in prj.ws.user_layers()]
beam = prj.explorer.promote(ids[:1], "Beam_01")
mode = prj.explorer.create("mode", "Seguimiento", [beam.id], category="Seguimiento")
prj.explorer.create("emitter", "Radar_A", [mode.id])
app.processEvents()

# Filtro derivado y combinación.
lay_f = prj.ws.new_from_filter("PW cortos", "pw < 0.6")
inter = prj.ws.combine("intersection", [ids[0], lay_f.id], derived=True)
print("capas:", [(l.name, l.kind, prj.ws.indices(l.id).size) for l in prj.ws.ordered()])

w.local_dtoa.setChecked(True)
app.processEvents()
w.grab().save(os.path.join(out, "editor.png"))

w.open_hist()
app.processEvents()
w._hist_dlg.grab().save(os.path.join(out, "histogramas.png"))

w.open_raster(1410.0, prj.ws.indices(prj.ws.RAW_ID))
app.processEvents()
w._raster_dlg.grab().save(os.path.join(out, "raster.png"))

# Seis gráficas (con AOA y MOP), ventana flotante y polar AOA-PA.
for p in ("aoa", "mop"):
    w.y_buttons[p].setChecked(True)
app.processEvents()
print("gráficas:", w.plots.y_params)
assert len(w.plots.y_params) == 6 and "mop" in w.plots.y_params
w.y_buttons["pbw"].setChecked(True) if w.y_buttons["pbw"].isEnabled() else None
assert len(w.plots.y_params) <= 6
w.a_float.setChecked(True)
app.processEvents()
assert w._plots_win is not None and w.plots.window() is w._plots_win
w._plots_win.resize(1400, 1100)
app.processEvents()
w._plots_win.grab().save(os.path.join(out, "graficas_flotantes.png"))
w.open_polar()
app.processEvents()
pv = w.polar
assert pv.drawn, "polar vacío"
# Selección con rectángulo en el polar: todo el plano.
m = pv._rmax * 2
pv._on_region(np.array([[-m, -m], [m, -m], [m, m], [-m, m]]), QtCore.Qt.NoModifier)
print("seleccionados en polar:", w.selection.size)
assert w.selection.size > 0
w.set_selection(prj.ws.indices(ids[0]))
app.processEvents()
w._polar_win.grab().save(os.path.join(out, "polar.png"))
pv.scale.setCurrentIndex(1)
pv.conv.setCurrentIndex(1)
app.processEvents()
w._polar_win.grab().save(os.path.join(out, "polar_db.png"))
w.a_float.setChecked(False)
app.processEvents()
assert w._plots_win is None and w.centralWidget() is w.plots

prj.ws.undo()
prj.ws.redo()
print("residual:", prj.ws.indices(prj.ws.RESIDUAL_ID).size, "de", len(prj.pdw))
print("OK")
w.prj.ws._undo.clear()
w.close()
