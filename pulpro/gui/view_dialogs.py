"""Visualizar: densidad (appdens), ordenación (apporden) y clustering 2D/3D (appclust)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets

from pulpro.analysis import views as V
from pulpro.core.pdw import LABELS
from pulpro.gui.analysis_base import GRAY, AnalysisDialog, SelectablePlot, layer_color_groups
from pulpro.gui.widgets import busy, error_box, qcolor

PARAMS_2D = ["pw", "pa", "pf", "aoa", "dtoa", "pbw", "toa"]


# ===================================================================== DENSIDAD
class DensityDialog(AnalysisDialog):
    """Nº de pulsos por intervalo de tiempo, apilado por capas, y TOA-PA debajo."""

    TITLE = "Densidad de pulsos"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Resolución temporal (s):"))
        self.res = QtWidgets.QDoubleSpinBox()
        self.res.setDecimals(6)
        self.res.setRange(0.0, 1e4)
        self.res.setValue(0.5)
        self.res.setSpecialValueText("automática")
        self.res.setToolTip("0 = automática (100 × DTOA media), como dens_toa.m. SITRADISER abre con 0,5 s.")
        h.addWidget(self.res)
        self.by_layer = QtWidgets.QCheckBox("Separar por capas")
        self.by_layer.setChecked(True)
        h.addWidget(self.by_layer)
        b = QtWidgets.QPushButton("Visualizar")
        b.clicked.connect(self.run)
        h.addWidget(b)
        h.addStretch(1)
        self.root.addLayout(h)
        self.bar = pg.PlotWidget()
        self.bar.showGrid(x=True, y=True, alpha=0.25)
        self.bar.setLabel("bottom", "t (µs)")
        self.bar.setLabel("left", "nº pulsos")
        self.bar.addLegend(offset=(10, 10))
        self.scatter = self.register_plot(SelectablePlot("TOA (µs)", "PA (V)"))
        self.scatter.pw.setXLink(self.bar)
        sp = QtWidgets.QSplitter()
        sp.setOrientation(pg.QtCore.Qt.Vertical)
        sp.addWidget(self.bar)
        sp.addWidget(self.scatter)
        self.root.addWidget(sp, 1)
        self.root.addWidget(QtWidgets.QLabel("Marque en la gráfica TOA-PA para pasar pulsos a la selección del editor."))

    @busy
    def run(self):
        idx = self.require(2)
        if idx is None:
            return
        prj = self.main.prj
        toa = self.v("toa", idx)
        _, _, res_t = V.dens_toa(toa, self.res.value() * 1e6)
        self.bar.clear()
        groups = layer_color_groups(prj, idx) if self.by_layer.isChecked() else [(None, idx)]
        edges0 = res_t * np.floor(toa.min() / res_t)
        edges = np.arange(edges0, toa.max() + res_t, res_t)
        if edges.size < 2:
            edges = np.array([edges0, edges0 + res_t])
        base = np.zeros(edges.size - 1)
        for lay, sub in groups:
            h, _ = np.histogram(self.v("toa", sub), bins=edges)
            col = GRAY if lay is None else lay.color
            it = pg.BarGraphItem(x0=edges[:-1], x1=edges[1:], y0=base, y1=base + h,
                                 brush=qcolor(col, 0.85), pen=None, name=("sin capa" if lay is None else lay.name))
            self.bar.addItem(it)
            base = base + h
        self.bar.setTitle(f"Resolución {res_t / 1e6:.6g} s · máx. {int(base.max()) if base.size else 0} pulsos/intervalo",
                          color="#9fc5ff")
        self.scatter.clear()
        if prj.pdw.has("pa"):
            self.scatter.add_layer_points(prj, idx, lambda i: self.v("toa", i), lambda i: self.v("pa", i))
        self.scatter.show_selection(self.main.selection)
        self.bar.autoRange()
        self.set_info(f"{idx.size} pulsos")


# =================================================================== ORDENACIÓN
class SortDialog(AnalysisDialog):
    """Valores de un descriptor ordenados de menor a mayor: cada meseta es un modo."""

    TITLE = "Ordenación de descriptores"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Descriptor:"))
        self.param = QtWidgets.QComboBox()
        h.addWidget(self.param)
        h.addWidget(QtWidgets.QLabel("Mín:"))
        self.vmin = QtWidgets.QLineEdit()
        self.vmin.setFixedWidth(100)
        h.addWidget(self.vmin)
        h.addWidget(QtWidgets.QLabel("Máx:"))
        self.vmax = QtWidgets.QLineEdit()
        self.vmax.setFixedWidth(100)
        h.addWidget(self.vmax)
        for txt, fn in (("Márgenes automáticos (5-95 %)", self._auto), ("Máx/mín", self._maxmin)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        self.by_layer = QtWidgets.QCheckBox("Una curva por capa")
        self.by_layer.setChecked(True)
        h.addWidget(self.by_layer)
        b = QtWidgets.QPushButton("Visualizar")
        b.clicked.connect(self.run)
        h.addWidget(b)
        h.addStretch(1)
        self.root.addLayout(h)
        self.plot = self.register_plot(SelectablePlot("nº pulso (ordenado)", ""))
        self.root.addWidget(self.plot, 1)
        self.root.addWidget(QtWidgets.QLabel("Las mesetas horizontales son valores repetidos (un modo o un emisor). "
                                             "Marque una meseta para seleccionar sus pulsos."))

    def refresh_sources(self, keep=False, default=None):
        super().refresh_sources(keep, default)
        cur = self.param.currentData()
        self.param.clear()
        for p in ("dtoa", "toa", "pa", "pw", "pf", "aoa", "pbw", "mop"):
            if self.main.prj.pdw.has(p):
                self.param.addItem(LABELS[p], p)
        i = self.param.findData(cur or "pf")
        self.param.setCurrentIndex(max(i, 0))

    def _values(self, idx):
        p = self.param.currentData()
        return np.asarray(self.main.prj.pdw.values(p, idx, local_dtoa=(p == "dtoa")), dtype=float)

    def _auto(self):
        idx = self.indices()
        if idx.size < 2:
            return
        mn, mx = V.percentile_margins(self._values(idx))
        self.vmin.setText(f"{mn:.6g}")
        self.vmax.setText(f"{mx:.6g}")
        self.run()

    def _maxmin(self):
        self.vmin.clear()
        self.vmax.clear()
        self.run()

    @staticmethod
    def _num(w):
        try:
            return float(w.text().replace(",", "."))
        except ValueError:
            return None

    @busy
    def run(self):
        idx = self.require(2)
        if idx is None:
            return
        prj = self.main.prj
        p = self.param.currentData()
        lo, hi = self._num(self.vmin), self._num(self.vmax)
        if lo is not None and hi is not None and hi < lo:
            error_box(self, self.TITLE, "Valor máximo inferior al mínimo")
            return
        self.plot.clear()
        self.plot.pw.setLabel("left", LABELS.get(p, p))
        groups = layer_color_groups(prj, idx) if self.by_layer.isChecked() else [(None, idx)]
        total = 0
        for z, (lay, sub) in enumerate(groups):
            vals = self._values(sub) if not (p == "dtoa" and not self.by_layer.isChecked()) else self._values(sub)
            sv, si = V.ordenar(vals, lo, hi)
            if sv.size == 0:
                continue
            total += sv.size
            col = GRAY if lay is None else lay.color
            self.plot.add_points(np.arange(1, sv.size + 1), sv, sub[si], col, 4, "o",
                                 "sin capa" if lay is None else lay.name, 1.0, z)
        if total == 0:
            error_box(self, self.TITLE, "Ningún valor comprendido en los márgenes")
            return
        self.plot.pw.setTitle(f"Ordenación {LABELS.get(p, p)} : nº de pulsos = {total}", color="#9fc5ff")
        self.plot.show_selection(self.main.selection)
        self.plot.vb.autoRange()
        self.set_info(f"{total} pulsos")


# =================================================================== CLUSTERING
class ClusterDialog(AnalysisDialog):
    """Clustering 2D por máximo del histograma bidimensional (cluster2.m) con vista 2D y 3D."""

    TITLE = "Clustering 2D/3D"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.result = None
        self.excluded = np.empty(0, dtype=np.int64)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("X:"))
        self.px = QtWidgets.QComboBox()
        h.addWidget(self.px)
        h.addWidget(QtWidgets.QLabel("Y:"))
        self.py = QtWidgets.QComboBox()
        h.addWidget(self.py)
        h.addWidget(QtWidgets.QLabel("Bins (0 = auto):"))
        self.nb = QtWidgets.QSpinBox()
        self.nb.setRange(0, 501)
        h.addWidget(self.nb)
        h.addWidget(QtWidgets.QLabel("Filtro (0 = auto):"))
        self.nf = QtWidgets.QSpinBox()
        self.nf.setRange(0, 51)
        h.addWidget(self.nf)
        h.addWidget(QtWidgets.QLabel("Ventana:"))
        self.mode = QtWidgets.QComboBox()
        self.mode.addItem("SITRADISER (RMS de la rejilla)", "sitradiser")
        self.mode.addItem("Ponderada ±2σ del cluster (PULPRO)", "ponderado")
        self.mode.setToolTip("SITRADISER toma una ventana ancha (RMS de la distancia de la rejilla al máximo).\n"
                             "La ponderada usa la región del histograma por encima de la mitad del máximo.")
        h.addWidget(self.mode)
        b = QtWidgets.QPushButton("Clustering")
        b.clicked.connect(lambda: self.run(reset=True))
        h.addWidget(b)
        b = QtWidgets.QPushButton("Siguiente cluster")
        b.setToolTip("Excluye los pulsos del cluster actual y busca el siguiente máximo")
        b.clicked.connect(self.next_cluster)
        h.addWidget(b)
        h.addStretch(1)
        self.root.addLayout(h)
        self.tabs = QtWidgets.QTabWidget()
        self.points = self.register_plot(SelectablePlot())
        self.tabs.addTab(self.points, "Puntos")
        self.img_pw = pg.PlotWidget()
        self.img = pg.ImageItem()
        self.img_pw.addItem(self.img)
        self.tabs.addTab(self.img_pw, "2D (histograma)")
        self.fig3d = None
        self.tab3d = QtWidgets.QWidget()
        QtWidgets.QVBoxLayout(self.tab3d)
        self.tabs.addTab(self.tab3d, "3D")
        self.tabs.currentChanged.connect(lambda i: self._draw3d() if i == 2 else None)
        self.root.addWidget(self.tabs, 1)
        out = QtWidgets.QHBoxLayout()
        self.res_lbl = QtWidgets.QLabel("")
        out.addWidget(self.res_lbl, 1)
        for txt, fn in (("Seleccionar cluster", self._select), ("Crear capa con el cluster", self._layer)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            out.addWidget(b)
        self.root.addLayout(out)

    def refresh_sources(self, keep=False, default=None):
        super().refresh_sources(keep, default)
        for combo, dflt in ((self.px, "pw"), (self.py, "pa")):
            cur = combo.currentData()
            combo.clear()
            for p in PARAMS_2D:
                if self.main.prj.pdw.has(p):
                    combo.addItem(LABELS[p], p)
            combo.setCurrentIndex(max(combo.findData(cur or dflt), 0))

    def _xy(self, idx):
        return self.v(self.px.currentData(), idx), self.v(self.py.currentData(), idx)

    def next_cluster(self):
        if self.result is None:
            return self.run(reset=True)
        self.excluded = np.union1d(self.excluded, self.result.idx_raw)
        self.run(reset=False)

    @busy
    def run(self, reset=True):
        idx = self.require(5)
        if idx is None:
            return
        if reset:
            self.excluded = np.empty(0, dtype=np.int64)
        work = np.setdiff1d(idx, self.excluded)
        if work.size < 3:
            error_box(self, self.TITLE, "No quedan pulsos para buscar más clusters")
            return
        x, y = self._xy(work)
        r = V.cluster2(x, y, self.nb.value() or None, self.nf.value() or None, self.mode.currentData())
        if r is None:
            return
        r.idx_raw = work[r.idx]
        self.result = r
        px, py = self.px.currentData(), self.py.currentData()
        self.points.clear()
        self.points.pw.setLabel("bottom", LABELS[px])
        self.points.pw.setLabel("left", LABELS[py])
        self.points.add_layer_points(self.main.prj, idx, lambda i: self.v(px, i), lambda i: self.v(py, i))
        cx, cy = self._xy(r.idx_raw)
        self.points.pw.addItem(pg.ScatterPlotItem(cx, cy, pen=pg.mkPen("#ff3030", width=1), brush=None, size=8))
        box = pg.PlotCurveItem([r.mx - r.dx, r.mx + r.dx, r.mx + r.dx, r.mx - r.dx, r.mx - r.dx],
                               [r.my - r.dy, r.my - r.dy, r.my + r.dy, r.my + r.dy, r.my - r.dy],
                               pen=pg.mkPen("#ff3030", width=1.5, style=pg.QtCore.Qt.DashLine))
        self.points.pw.addItem(box)
        self.points.pw.setTitle(f"Puntos totales: {idx.size}   En el cluster: {r.idx.size}", color="#9fc5ff")
        self.points.show_selection(self.main.selection)
        # 2D
        self.img.setImage(r.h.T, autoLevels=True)
        bx = r.x[1] - r.x[0] if r.x.size > 1 else 1
        by = r.y[1] - r.y[0] if r.y.size > 1 else 1
        self.img.setRect(pg.QtCore.QRectF(r.x[0] - bx / 2, r.y[0] - by / 2, bx * r.x.size, by * r.y.size))
        self.img.setColorMap(pg.colormap.get("inferno"))
        self.img_pw.setLabel("bottom", LABELS[px])
        self.img_pw.setLabel("left", LABELS[py])
        self.img_pw.setTitle(f"Máximo en ({r.mx:.4g}, {r.my:.4g})", color="#9fc5ff")
        self.img_pw.autoRange()
        self.res_lbl.setText(f"Cluster: {LABELS[px]} = {r.mx:.5g} ± {r.dx:.4g}   {LABELS[py]} = {r.my:.5g} ± {r.dy:.4g}"
                             f"   · {r.idx.size} pulsos · bins {r.n_bins}, filtro {r.f_len}"
                             + (f" · excluidos {self.excluded.size}" if self.excluded.size else ""))
        if self.tabs.currentIndex() == 2:
            self._draw3d()

    def _draw3d(self):
        r = self.result
        if r is None:
            return
        from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg
        from matplotlib.figure import Figure
        lay = self.tab3d.layout()
        if self.fig3d is None:
            self.fig3d = Figure(facecolor="#14161a")
            self.canvas3d = FigureCanvasQTAgg(self.fig3d)
            lay.addWidget(self.canvas3d)
        self.fig3d.clear()
        ax = self.fig3d.add_subplot(111, projection="3d")
        ax.set_facecolor("#14161a")
        X, Y = np.meshgrid(r.x, r.y)
        ax.plot_surface(X, Y, r.h, cmap="inferno_r", linewidth=0, antialiased=True)
        ax.scatter([r.mx], [r.my], [r.h.max()], color="cyan", marker="D")
        ax.text(r.mx, r.my, r.h.max(), f"  {r.mx:.4g}, {r.my:.4g}", color="cyan")
        for a in (ax.xaxis, ax.yaxis, ax.zaxis):
            a.label.set_color("#c8ccd2")
            a.set_tick_params(colors="#c8ccd2")
        ax.set_xlabel(LABELS[self.px.currentData()])
        ax.set_ylabel(LABELS[self.py.currentData()])
        self.canvas3d.draw_idle()

    def _select(self):
        if self.result is not None:
            self.main.set_selection(self.result.idx_raw)

    def _layer(self):
        r = self.result
        if r is None:
            return
        px, py = self.px.currentData(), self.py.currentData()
        self.make_layer(f"Cluster_{px.upper()}{r.mx:.3g}_{py.upper()}{r.my:.4g}", r.idx_raw,
                        f"{px}={r.mx:.5g}±{r.dx:.4g}, {py}={r.my:.5g}±{r.dy:.4g}")
