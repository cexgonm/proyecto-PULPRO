"""Prueba sin pantalla del cursor de pulso: clic real sobre un pulso → ventanita; ← → pulso a pulso.

Uso: python tests/gui_smoke_cursor.py [carpeta_capturas]
"""
import os
import re
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtCore, QtTest, QtWidgets  # noqa: E402
import numpy as np  # noqa: E402

from pulpro.gui import main_window as mw  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
mw.apply_theme(app)
w = mw.MainWindow()
w.resize(1600, 950)
w.show()
from pulpro.core.project import Project  # noqa: E402
from pulpro.sim.synthetic import demo_scenario  # noqa: E402
w.load_project_obj(Project(demo_scenario()[0]), "escenario sintético")   # 0,4 s, verdad PRI
app.processEvents()
pa = w.plots
cur = pa.cursor
toa = w.prj.pdw.get("toa")

# Zoom a unos pocos pulsos para poder hacer clic sobre uno.
vb = pa.plots[0].getViewBox()
pa.plots[0].setXRange(toa[500], toa[530], padding=0)
app.processEvents()
pan = pa.panels()[0]
x, y, ii, _n = pan.drawn[-1]
k = int(np.searchsorted(x, toa[510]))
target = int(ii[k])
sp = vb.mapViewToScene(QtCore.QPointF(x[k], y[k]))
vp = pa.glw.mapFromScene(sp)
QtTest.QTest.mouseClick(pa.glw.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, vp)
app.processEvents()
print("clic →", cur.raw, "objetivo", target)
assert cur.raw >= 0 and abs(toa[cur.raw] - toa[target]) < 1e-6 * max(1, abs(toa[target])) or cur.raw == target
assert cur.info.isVisible() and len(cur.marks) == len(pa.plots)
w.grab().save(os.path.join(out, "cursor_clic.png"))
print(cur.info.text())

r0 = cur.raw
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Right)
r1 = cur.raw
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Right)
r2 = cur.raw
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Left)
assert toa[r1] >= toa[r0] and toa[r2] >= toa[r1] and r1 != r0 and r2 != r1, (r0, r1, r2)
assert cur.raw == r1
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Right, QtCore.Qt.ShiftModifier)
print("→ →  ←  Mayús+→:", r0, r1, r2, cur.raw)
for _ in range(40):                                  # sale de la vista: debe seguirle
    QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Right)
x1, x2 = vb.viewRange()[0]
assert x1 <= toa[cur.raw] <= x2, "la vista no sigue al pulso"
app.processEvents()
w.grab().save(os.path.join(out, "cursor_avance.png"))
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_End)
assert toa[cur.raw] == toa.max()
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Home)
assert toa[cur.raw] == toa.min()

# Recorrer todos los pulsos de la gráfica uno a uno da cada pulso dibujado exactamente una vez.
import time  # noqa: E402
t0 = time.perf_counter()
for _ in range(20):
    QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Right)
print(f"tiempo por pulsación: {(time.perf_counter() - t0) / 20 * 1000:.0f} ms")
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Home)
seen = [cur.raw]
xw = cur.where(pan, cur.raw)[0]
while True:
    nb = cur._neighbor(pan, xw, seen[-1], True)
    if nb is None:
        break
    xw = nb[0]
    seen.append(nb[1])
n_drawn = len(np.unique(np.concatenate([d[2] for d in pan.drawn])))
print("recorridos", len(seen), "dibujados", n_drawn, "repetidos", len(seen) - len(set(seen)))
assert len(set(seen)) == len(seen) == n_drawn

# Redibujar mantiene el cursor; Esc lo cierra.
pa.redraw()
assert cur.info.isVisible()
QtTest.QTest.keyClick(pa.glw, QtCore.Qt.Key_Escape)
assert cur.raw == -1 and not cur.info.isVisible() and not cur.marks

# Ventana de análisis (densidad TOA-PA): clic con el ratón, → y Esc.
from pulpro.gui.view_dialogs import DensityDialog  # noqa: E402
d = DensityDialog(w)
d.refresh_sources()
d.resize(1100, 700)
d.show()
d.run()
app.processEvents()
sp_ = d.scatter
sp_.pw.setXRange(toa[1000], toa[1020], padding=0)
app.processEvents()
x, y, ii = sp_.drawn[0]
k = int(np.argmin(np.abs(x - toa[1010])))
vp = sp_.pw.mapFromScene(sp_.vb.mapViewToScene(QtCore.QPointF(x[k], y[k])))
QtTest.QTest.mouseClick(sp_.pw.viewport(), QtCore.Qt.LeftButton, QtCore.Qt.NoModifier, vp)
app.processEvents()
print("análisis: clic →", sp_.cursor.raw, "objetivo", int(ii[k]))
assert sp_.cursor.raw == int(ii[k]) and sp_.cursor.info.isVisible()
print(re.sub("<[^>]+>", " ", sp_.cursor.info.text()))
QtTest.QTest.keyClick(sp_.pw, QtCore.Qt.Key_Right)
assert toa[sp_.cursor.raw] > toa[int(ii[k])]
d.grab().save(os.path.join(out, "cursor_analisis.png"))
d.run()                                               # recalcular vacía la gráfica: el cursor se olvida
assert sp_.cursor.raw == -1 and not sp_.cursor.info.isVisible()
print("OK")
