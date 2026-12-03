"""Prueba sin pantalla del menú Preprocesado: LeCroy → PDW → NG-PDW con señal → intrapulso, y CSV.

Uso: python tests/gui_smoke_preproc.py [carpeta_capturas]
"""
import os
import sys
import tempfile

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtCore, QtWidgets  # noqa: E402

from pulpro.gui.main_window import MainWindow  # noqa: E402
from pulpro.gui.preproc_dialogs import CsvDialog, IndraIntraDialog, PreprocDialog  # noqa: E402

LAM = r"C:\Users\cesareo\Desktop\pulpro\ejemplos\capturas lecroy\almeria2017\14NOV\GHAZAOUETAD.lam"
out = sys.argv[1] if len(sys.argv) > 1 else tempfile.mkdtemp()
os.makedirs(out, exist_ok=True)
app = QtWidgets.QApplication.instance() or QtWidgets.QApplication([])
w = MainWindow()
w.resize(1400, 900)
w.show()
names = [a.text() for a in w.menuBar().actions()]
assert "&Preprocesado" in names, names
print("menús:", ", ".join(n.replace("&", "") for n in names))

d = PreprocDialog(w, w, LAM)
d.fm.setValue(50)
d.unir.setValue(5)
d.seg_num.setValue(80)
d.seg_view.setValue(3)
d.show()
app.processEvents()
d.grab().save(os.path.join(out, "preprocesado.png"))
d.run()
print("preprocesado:", d.res.text())
assert d.pdw is not None and len(d.pdw) > 70
ng = os.path.join(tempfile.mkdtemp(), "ghaz.ngpdw")
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (ng, ""))
w._confirm_discard = lambda: True
import pulpro.gui.preproc_dialogs as PD  # noqa: E402
PD.ask_signal_mode = lambda *a, **k: "externo"
# ---- opciones del original: información adicional, señales, trazas y revisar sin guardar
d.show_info()
tb = d._info_dlg.findChild(QtWidgets.QTableWidget)
print("información adicional:", tb.rowCount(), "campos")
assert tb.rowCount() > 8
d._info_dlg.grab().save(os.path.join(out, "preprocesado_info.png"))
d._info_dlg.close()
assert d.show_ch["I/Q"].isEnabled()                      # LeCroy trae .li
d.show_ch["I/Q"].setChecked(True)
d.show_segment()
app.processEvents()
assert d.p_iq.isVisible() and d.p_iq.listDataItems()
d.grab().save(os.path.join(out, "preprocesado_iq.png"))
n_full = len(d.pdw)
seen = []
orig_draw = d._draw
d._draw = lambda k, *a: (seen.append(k), orig_draw(k, *a))
d.trazas.setChecked(True)
d.seg_num.setValue(12)
d.run()
d._draw = orig_draw
print("trazas: segmentos dibujados", seen[:5], "…", len(seen))
assert len(seen) == 12 and d.seg_view.value() == seen[-1]
d.trazas.setChecked(False)
d.seg_num.setValue(80)
d.run()
assert len(d.pdw) == n_full
d.review()
app.processEvents()
assert w.prj is not None and len(w.prj.pdw) == n_full and w.prj.signal_path == d.sig.path
assert w.signal_file(ask=False) is not None
print("revisar sin guardar:", len(w.prj.pdw), "pulsos en el editor con su señal")
d.save(".ngpdw")
assert os.path.isfile(ng[:-5] + "ngiq"), "falta el .ngiq"
app.processEvents()
assert w.prj is not None and len(w.prj.pdw) == len(d.pdw)
sig = w.signal_file(ask=False)
print("señal del NG-PDW:", sig.describe())
assert sig.fmt == "NG-PDW"

from pulpro.gui.signal_dialogs import IntraDialog  # noqa: E402
w.open_tool(IntraDialog)
app.processEvents()
for tl in app.topLevelWidgets():
    if isinstance(tl, IntraDialog):
        tl.grab().save(os.path.join(out, "intrapulso_desde_ngpdw.png"))

csvp = os.path.join(tempfile.mkdtemp(), "pulsos.csv")
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (csvp, ""))
c = CsvDialog(w)
c.exec = lambda: QtWidgets.QDialog.Accepted
c.run()
print("CSV:", csvp, os.path.getsize(csvp), "bytes")
IndraIntraDialog(w, w)
w.grab().save(os.path.join(out, "principal_ngpdw.png"))
# ---- grabación continua de un receptor (SigMF I/Q): envolvente → PDW → NG-PDW con señal
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import pathlib  # noqa: E402
from test_preproc import _esm_recording  # noqa: E402
ng0, _t, _p, _cs = _esm_recording(pathlib.Path(tempfile.mkdtemp()))
d2 = PreprocDialog(w, w, _cs.path)
d2.show()
app.processEvents()
d2.grab().save(os.path.join(out, "preprocesado_continuo.png"))
d2.run()
print("continua:", d2.res.text(), "| verdad:", len(ng0))
assert d2.pdw is not None and abs(len(d2.pdw) - len(ng0)) <= 0.05 * len(ng0)
ng3 = os.path.join(tempfile.mkdtemp(), "rx.ngpdw")
QtWidgets.QFileDialog.getSaveFileName = staticmethod(lambda *a, **k: (ng3, ""))
d2.save(".ngpdw")
print("señal:", w.signal_file(ask=False).describe())
print("OK")
