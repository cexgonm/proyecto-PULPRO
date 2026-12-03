"""Prueba de humo de intrapulso y forma de pulso con la señal de prueba de SITRADISER.

Uso: python tests/gui_smoke_fase2b.py <carpeta_capturas> [ruta senal_pulsada.mcm]
"""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from PySide6 import QtWidgets  # noqa: E402

from pulpro.gui import main_window as mw  # noqa: E402
from pulpro.gui.signal_dialogs import IntraDialog, SlopesDialog  # noqa: E402

out = sys.argv[1] if len(sys.argv) > 1 else "."
mcm = sys.argv[2] if len(sys.argv) > 2 else r"C:\Users\cesareo\Desktop\pulpro\SITRADISER_v6.1\senales_test\senal_pulsada.mcm"
os.makedirs(out, exist_ok=True)
QtWidgets.QMessageBox.question = staticmethod(lambda *a, **k: QtWidgets.QMessageBox.Yes)
QtWidgets.QInputDialog.getText = staticmethod(lambda *a, **k: (k.get("text", "Capa"), True))
QtWidgets.QMessageBox.warning = staticmethod(lambda *a, **k: print("AVISO:", a[2] if len(a) > 2 else a))

app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv)
mw.apply_theme(app)
w = mw.MainWindow()
w.show()
w.open_mcm(mcm)
assert w.signal_file(ask=False) is not None, "no se encuentra la señal asociada al .mcm"
print(w._signal.describe())


def shot(dlg, name):
    dlg.resize(1400, 900)
    app.processEvents()
    dlg.grab().save(os.path.join(out, name))


def raw_source(dlg):
    dlg.refresh_sources()
    dlg.source.setCurrentIndex(next(i for i in range(dlg.source.count()) if "RAW" in dlg.source.itemText(i)))


d = w.open_tool(IntraDialog)
raw_source(d)
d.first.setValue(1)
d.npul.setValue(40)
d.analyze()
print("intrapulso:", d.sum_lbl.text())
assert len(d.results) >= 30
d.show_pulse(sorted(d.results)[15])
shot(d, "f2b_intra_pulso.png")
d.tabs.setCurrentIndex(1)
shot(d, "f2b_intra_resumen.png")
d._layers()
d._store()

d = w.open_tool(SlopesDialog)
raw_source(d)
d.npul.setValue(40)
d.run()
for k, name in enumerate(["pendientes", "superpuestas", "lineal", "cascada", "plano", "galibos", "histogramas"]):
    d.tool.setCurrentIndex(k)
    app.processEvents()
    if name in ("pendientes", "superpuestas", "galibos", "plano"):
        shot(d, f"f2b_forma_{name}.png")
d._results()
print(d.txt.toPlainText().splitlines()[-2:])
d._store()
d._move(1)
print("capas:", [(l.name, w.prj.ws.indices(l.id).size) for l in w.prj.ws.ordered()])
print("OK")
w.prj.ws._undo.clear()
w.close()
