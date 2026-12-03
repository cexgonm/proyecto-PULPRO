"""Herramientas auxiliares del editor: histogramas, raster, filtros, división y textos."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.core import filters
from pulpro.core.pdw import LABELS
from pulpro.gui.widgets import (MODE_LASSO, MODE_NAV, MODE_RECT, SelViewBox, busy, error_box, plain_axes,
                                points_in_polygon, qcolor)

Qt = QtCore.Qt

HIST_PARAMS = ["dtoa", "pa", "pw", "pf", "aoa", "ttc", "pbw", "mop", "snr", "chan", "imod"]


# =================================================================== HISTOGRAMAS
class HistogramDialog(QtWidgets.QDialog):
    """Histogramas de descriptores (como 'Histogramas' de SITRADISER), por capas superpuestas."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Histogramas")
        self.resize(1100, 760)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Datos:"))
        self.source = QtWidgets.QComboBox()
        self.source.addItems(["Capas visibles (superpuestas)", "Selección", "Capa actual", "RAW"])
        h.addWidget(self.source)
        h.addWidget(QtWidgets.QLabel("Bins:"))
        self.bins = QtWidgets.QSpinBox()
        self.bins.setRange(5, 5000)
        self.bins.setValue(200)
        h.addWidget(self.bins)
        self.local = QtWidgets.QCheckBox("DTOA dentro de cada capa")
        self.local.setChecked(True)
        h.addWidget(self.local)
        self.checks = {}
        for p in HIST_PARAMS:
            c = QtWidgets.QCheckBox(p.upper())
            c.setChecked(p in ("dtoa", "pa", "pw", "pf"))
            self.checks[p] = c
            h.addWidget(c)
        b = QtWidgets.QPushButton("Actualizar")
        b.clicked.connect(self.refresh)
        h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        self.glw = pg.GraphicsLayoutWidget()
        v.addWidget(self.glw, 1)
        self.stats = QtWidgets.QPlainTextEdit()
        self.stats.setReadOnly(True)
        self.stats.setMaximumHeight(150)
        v.addWidget(self.stats)
        for w in (self.source, ):
            w.currentIndexChanged.connect(self.refresh)

    def _groups(self):
        prj = self.main.prj
        ws = prj.ws
        mode = self.source.currentIndex()
        if mode == 0:
            out = []
            for lay in ws.selectable_layers():
                if lay.kind == "raw" and len(ws.selectable_layers()) > 1:
                    continue
                idx = ws.indices(lay.id)
                if idx.size:
                    out.append((lay.name, lay.color, idx))
            return out
        if mode == 1:
            return [("Selección", "#ffff00", self.main.selection)] if self.main.selection.size else []
        if mode == 2:
            cur = ws.current
            return [(cur.name, cur.color, ws.indices(cur.id))] if cur is not None else []
        return [("RAW", "#c8c8c8", ws.indices(ws.RAW_ID))]

    @busy
    def refresh(self, *_):
        self.glw.clear()
        prj = self.main.prj
        if prj is None:
            return
        groups = self._groups()
        params = [p for p, c in self.checks.items() if c.isChecked() and prj.pdw.has(p)]
        lines = []
        for k, p in enumerate(params):
            pl = self.glw.addPlot(row=k // 2, col=k % 2)
            plain_axes(pl)
            pl.setLabel("bottom", LABELS.get(p, p))
            pl.setLabel("left", "Nº pulsos")
            pl.showGrid(x=True, y=True, alpha=0.25)
            allv = [prj.pdw.values(p, g[2], local_dtoa=self.local.isChecked()) for g in groups]
            allv = [a[np.isfinite(a)] for a in allv]
            if not any(a.size for a in allv):
                continue
            cat = np.concatenate([a for a in allv if a.size])
            lo, hi = np.percentile(cat, [0.5, 99.5]) if p == "dtoa" else (cat.min(), cat.max())
            if hi <= lo:
                hi = lo + 1
            edges = np.linspace(lo, hi, self.bins.value() + 1)
            for (name, color, _idx), vals in zip(groups, allv):
                if vals.size == 0:
                    continue
                hgt, _ = np.histogram(vals, bins=edges)
                pl.plot(edges, hgt, stepMode="center", pen=pg.mkPen(color, width=1.3),
                        fillLevel=0 if len(groups) == 1 else None,
                        brush=qcolor(color, 0.35) if len(groups) == 1 else None)
                mode_v = 0.5 * (edges[np.argmax(hgt)] + edges[np.argmax(hgt) + 1])
                lines.append(f"{name:28s} {p.upper():5s} n={vals.size:7d}  media={np.mean(vals):12.4f}  "
                             f"desv={np.std(vals):10.4f}  moda={mode_v:12.4f}  min={vals.min():12.4f}  max={vals.max():12.4f}")
        self.stats.setPlainText("\n".join(lines))


# ======================================================================= RASTER
class RasterDialog(QtWidgets.QDialog):
    """Raster TOA módulo PRI: un tren con el PRI correcto aparece como una línea horizontal."""

    selectPulses = QtCore.Signal(object, object)

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Raster (TOA módulo PRI)")
        self.resize(1100, 700)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.src = np.empty(0, dtype=np.int64)
        self.drawn = []
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("PRI (µs):"))
        self.pri = QtWidgets.QDoubleSpinBox()
        self.pri.setDecimals(4)
        self.pri.setRange(0.001, 1e8)
        self.pri.setValue(1000.0)
        self.pri.setSingleStep(0.1)
        self.pri.valueChanged.connect(self._redraw)
        h.addWidget(self.pri)
        h.addWidget(QtWidgets.QLabel("Ajuste fino ±2 %:"))
        self.fine = QtWidgets.QSlider(Qt.Horizontal)
        self.fine.setRange(-1000, 1000)
        self.fine.valueChanged.connect(self._redraw)
        h.addWidget(self.fine, 2)
        self.lbl = QtWidgets.QLabel()
        h.addWidget(self.lbl)
        self.mode = QtWidgets.QComboBox()
        self.mode.addItems(["Navegar", "Rectángulo", "Lazo"])
        self.mode.currentIndexChanged.connect(self._set_mode)
        h.addWidget(self.mode)
        v.addLayout(h)
        self.vb = SelViewBox()
        self.vb.sigRegion.connect(self._on_region)
        self.pw = pg.PlotWidget(viewBox=self.vb)
        self.pw.showGrid(x=True, y=True, alpha=0.25)
        plain_axes(self.pw.getPlotItem())
        self.pw.setLabel("bottom", "TOA (µs)")
        self.pw.setLabel("left", "TOA módulo PRI (µs)")
        v.addWidget(self.pw, 1)
        v.addWidget(QtWidgets.QLabel("Seleccione con rectángulo o lazo una línea horizontal para pasar sus "
                                     "pulsos a la selección del editor (Mayús: añadir, Ctrl: quitar)."))

    def _set_mode(self, i):
        self.vb.set_mode([MODE_NAV, MODE_RECT, MODE_LASSO][i])

    def set_data(self, pri_value: float | None, src_idx: np.ndarray) -> None:
        self.src = np.asarray(src_idx, dtype=np.int64)
        if pri_value:
            self.pri.blockSignals(True)
            self.pri.setValue(pri_value)
            self.pri.blockSignals(False)
        self.fine.setValue(0)
        self._redraw()
        self.vb.autoRange()

    def current_pri(self) -> float:
        return self.pri.value() * (1 + self.fine.value() / 1000 * 0.02)

    def _redraw(self, *_):
        prj = self.main.prj
        if prj is None or self.src.size == 0:
            return
        P = self.current_pri()
        self.lbl.setText(f"PRI efectivo = {P:.5f} µs")
        toa = prj.pdw.get("toa")
        t0 = toa[self.src[0]]
        rng = self.vb.viewRange()
        self.pw.clear()
        self.drawn = []
        remaining = self.src
        # La capa de mayor prioridad "reclama" primero sus pulsos (mismo criterio que el editor).
        layers = [l for l in prj.ws.selectable_layers() if not l.is_system]
        groups = []
        for lay in layers:
            ii = np.intersect1d(remaining, prj.ws.indices(lay.id), assume_unique=True)
            if ii.size:
                groups.append((lay, ii))
                remaining = np.setdiff1d(remaining, ii, assume_unique=True)
        if remaining.size:
            groups.insert(0, (prj.ws.get(prj.ws.RAW_ID), remaining))
        for lay, ii in groups:
            x = toa[ii]
            y = np.mod(x - t0, P)
            self.pw.plot(x, y, pen=None, symbol="o", symbolSize=max(2, lay.size - 1), symbolPen=None,
                         symbolBrush=qcolor(lay.color, lay.alpha))
            self.drawn.append((x, y, ii))
        sel = self.main.selection
        if sel.size:
            m = np.isin(self.src, sel)
            if m.any():
                x = toa[self.src[m]]
                self.pw.plot(x, np.mod(x - t0, P), pen=None, symbol="o", symbolSize=8, symbolBrush=None,
                             symbolPen=pg.mkPen("#ffff00"))
        if rng and np.isfinite(rng[0][0]):
            self.vb.setRange(xRange=rng[0], padding=0)
            self.vb.setYRange(0, P, padding=0.02)

    def _on_region(self, poly, mods):
        parts = [ii[points_in_polygon(x, y, poly)] for x, y, ii in self.drawn]
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        self.selectPulses.emit(idx, mods)
        self._redraw()


# ======================================================================= FILTRO
class FilterDialog(QtWidgets.QDialog):
    HELP = ("Variables: toa, dtoa, pa, pw, pf, aoa, ttc, pbw, mop, snr, chan, imod, npulso\n"
            "MOP: -1 ¿?, 0 ESP, 1 CW, 2 FASE, 3 FREC   (ej.: mop == 3)\n"
            "Operadores: < <= > >= == != and or not (también Y, O, NO, &, |, ~)\n"
            "Funciones: between(x, a, b), abs(x)\n"
            "Ejemplos:   pf > 9000 and pf < 9500 and pw < 2\n"
            "            between(aoa, 30, 40) or pa >= 0.8")

    def __init__(self, main, parent=None, expr: str = "", name: str = "", base: str | None = None,
                 derived: bool = True, edit_only: bool = False):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("Capa por filtro paramétrico")
        f = QtWidgets.QFormLayout(self)
        self.name = QtWidgets.QLineEdit(name or "Filtro")
        self.expr = QtWidgets.QLineEdit(expr)
        self.expr.setPlaceholderText("pf > 9000 and pw < 2")
        self.base = QtWidgets.QComboBox()
        self.base.addItem("RAW (toda la captura)", None)
        for lay in main.prj.ws.ordered():
            if lay.kind != "raw":
                self.base.addItem(lay.name, lay.id)
        if base:
            self.base.setCurrentIndex(max(0, self.base.findData(base)))
        self.derived = QtWidgets.QCheckBox("Capa derivada (guarda la regla y se recalcula)")
        self.derived.setChecked(derived)
        self.count = QtWidgets.QLabel("")
        help_l = QtWidgets.QLabel(self.HELP)
        help_l.setStyleSheet("font-family: Consolas, monospace; color: #9aa;")
        f.addRow("Nombre:", self.name)
        f.addRow("Expresión:", self.expr)
        f.addRow("Aplicar sobre:", self.base)
        if not edit_only:
            f.addRow("", self.derived)
        f.addRow(help_l)
        f.addRow("Resultado:", self.count)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        pr = bb.addButton("Probar", QtWidgets.QDialogButtonBox.ActionRole)
        pr.clicked.connect(self.preview)
        bb.accepted.connect(self._accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.expr.textChanged.connect(lambda *_: self.count.setText(""))

    def preview(self) -> bool:
        ws = self.main.prj.ws
        b = self.base.currentData()
        try:
            idx = filters.evaluate(self.expr.text(), self.main.prj.pdw, ws.indices(b) if b else None)
        except Exception as e:  # noqa: BLE001
            self.count.setText(f"<span style='color:#e6194b'>{e}</span>")
            return False
        self.count.setText(f"{idx.size} PDWs cumplen el filtro")
        return True

    def _accept(self):
        if self.preview():
            self.accept()


# ======================================================================= DIVIDIR
class SplitDialog(QtWidgets.QDialog):
    def __init__(self, main, layer_name: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Dividir capa «{layer_name}»")
        f = QtWidgets.QFormLayout(self)
        self.param = QtWidgets.QComboBox()
        for p in main.prj.pdw.available():
            if p != "npulso":
                self.param.addItem(LABELS.get(p, p), p)
        self.param.setCurrentIndex(max(0, self.param.findData("pf")))
        self.method = QtWidgets.QComboBox()
        self.method.addItems(["Agrupamiento (k-medias 1-D)", "Cortes en valores dados"])
        self.k = QtWidgets.QSpinBox()
        self.k.setRange(2, 50)
        self.k.setValue(2)
        self.edges = QtWidgets.QLineEdit()
        self.edges.setPlaceholderText("p. ej. 9300, 9500")
        f.addRow("Descriptor:", self.param)
        f.addRow("Método:", self.method)
        f.addRow("Nº de grupos:", self.k)
        f.addRow("Cortes:", self.edges)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def values(self):
        edges = None
        if self.method.currentIndex() == 1:
            try:
                edges = [float(x) for x in self.edges.text().replace(";", ",").split(",") if x.strip()]
            except ValueError:
                edges = None
        return self.param.currentData(), edges, self.k.value()


# ======================================================================= TEXTO
class TextDialog(QtWidgets.QDialog):
    def __init__(self, title: str, text: str, parent=None):
        super().__init__(parent)
        self.setWindowTitle(title)
        self.resize(900, 600)
        v = QtWidgets.QVBoxLayout(self)
        t = QtWidgets.QPlainTextEdit(text)
        t.setReadOnly(True)
        t.setStyleSheet("font-family: Consolas, monospace;")
        v.addWidget(t)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Close)
        bb.rejected.connect(self.reject)
        bb.accepted.connect(self.accept)
        v.addWidget(bb)


def error(parent, exc):
    error_box(parent, "PULPRO", exc)
