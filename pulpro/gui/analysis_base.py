"""Base común de las ventanas de análisis de la fase 2.

* Barra de datos: selección, capa actual, cualquier capa, residual, RAW o una
  entidad del Signal Explorer (las mismas fuentes que el cálculo de PRI).
* Las gráficas de puntos se colorean con el color de la capa visible de mayor
  prioridad que contiene cada pulso (igual que el editor).
* Salidas: pasar pulsos a la selección del editor, crear capas y guardar el
  resultado en el proyecto (para el informe).
"""
from __future__ import annotations

from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.gui.polar_view import layer_draw_order
from pulpro.gui.pulse_cursor import Panel, PulseCursor
from pulpro.gui.widgets import (LodManager, MODE_LASSO, MODE_NAV, MODE_RECT, SEL_COLOR, SelViewBox, error_box, plain_axes,
                                points_in_polygon, qcolor)

Qt = QtCore.Qt
GRAY = "#8a8f98"


def layer_color_groups(prj, idx: np.ndarray):
    """Reparte ``idx`` por la capa visible de mayor prioridad que contiene cada pulso.

    Devuelve [(capa o None, subíndices)] de abajo a arriba; None = pulsos que no
    están en ninguna capa visible (se pintan en gris).
    """
    idx = np.asarray(idx, dtype=np.int64)
    if idx.size == 0:
        return []
    ws = prj.ws
    order = layer_draw_order(ws)
    owner = np.full(idx.size, -1)
    for k, lay in enumerate(order):                  # el último (más prioritario) gana
        owner[np.isin(idx, ws.indices(lay.id))] = k
    out = []
    if (owner < 0).any():
        out.append((None, idx[owner < 0]))
    for k, lay in enumerate(order):
        m = owner == k
        if m.any():
            out.append((lay, idx[m]))
    return out


class SelectablePlot(QtWidgets.QWidget):
    """PlotWidget con selección por rectángulo/lazo y registro de los puntos dibujados."""

    regionSelected = QtCore.Signal(object, object)      # índices RAW, modificadores

    def __init__(self, xlabel: str = "", ylabel: str = "", parent=None):
        super().__init__(parent)
        self.vb = SelViewBox()
        self.vb.set_mode(MODE_RECT)
        self.vb.sigRegion.connect(self._on_region)
        self.pw = pg.PlotWidget(viewBox=self.vb)
        self.pw.showGrid(x=True, y=True, alpha=0.25)
        plain_axes(self.pw.getPlotItem())
        self.pw.setLabel("bottom", xlabel)
        self.pw.setLabel("left", ylabel)
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.pw)
        self.drawn: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.sel_item = None
        self.lod = LodManager(self.vb, self)
        self.names: list[str] = []
        self.pdw_fn = lambda: None
        self.x_label, self.y_label = xlabel or "X", ylabel or "Y"
        # Cursor de pulso: clic → datos del pulso; ← → pulso a pulso (Mejora de PULPRO).
        self.cursor = PulseCursor(lambda: [Panel(self.pw.getPlotItem(),
                                                 [(x, y, ii, n) for (x, y, ii), n in zip(self.drawn, self.names)],
                                                 None, None, self.pw.getPlotItem().getAxis("bottom").labelText
                                                 or self.x_label,
                                                 self.pw.getPlotItem().getAxis("left").labelText or self.y_label)],
                                  lambda: self.pdw_fn(), self)
        self.cursor.attach(self.pw)

    def clear(self):
        self.pw.clear()
        self.drawn = []
        self.names = []
        self.cursor.forget()
        self.sel_item = None
        self.lod.clear()

    def set_mode(self, mode: str):
        self.vb.set_mode(mode)

    def add_points(self, x, y, idx=None, color=GRAY, size=5, symbol="o", name=None, alpha=1.0, z=0):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        it = pg.ScatterPlotItem(pen=None, brush=qcolor(color, alpha), size=size, symbol=symbol, name=name)
        it.setZValue(z)
        self.pw.addItem(it)
        self.lod.add(it, x, y, size)
        if idx is not None:
            self.drawn.append((x, y, np.asarray(idx, dtype=np.int64)))
            self.names.append(name or "")
        return it

    def add_layer_points(self, prj, idx, xv, yv, size_scale=1.0):
        """Puntos coloreados por capa. ``xv``/``yv`` son funciones idx → valores."""
        for z, (lay, sub) in enumerate(layer_color_groups(prj, idx)):
            if lay is None:
                self.add_points(xv(sub), yv(sub), sub, GRAY, 4 * size_scale, "o", "sin capa", 0.8, z)
            else:
                self.add_points(xv(sub), yv(sub), sub, lay.color, max(2, lay.size * size_scale * 0.6),
                                lay.symbol, lay.name, lay.alpha, z + 1)

    def show_selection(self, sel: np.ndarray):
        if self.sel_item is None:
            self.sel_item = pg.ScatterPlotItem(pen=pg.mkPen(SEL_COLOR, width=1.2), brush=None, size=9)
            self.sel_item.setZValue(10_000)
            self.pw.addItem(self.sel_item)
        xs, ys = [], []
        if sel is not None and np.size(sel):
            for x, y, ii in self.drawn:
                m = np.isin(ii, sel)
                if m.any():
                    xs.append(x[m]); ys.append(y[m])
        if xs:
            self.sel_item.setData(*self.lod.points(np.concatenate(xs), np.concatenate(ys)))
        else:
            self.sel_item.setData([], [])

    def _on_region(self, poly, mods):
        parts = [ii[points_in_polygon(x, y, poly)] for x, y, ii in self.drawn]
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        self.regionSelected.emit(idx, mods)


class AnalysisDialog(QtWidgets.QDialog):
    """Ventana no modal con barra de datos y utilidades de salida."""

    TITLE = "Análisis"

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle(f"PULPRO · {self.TITLE}")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1250, 820)
        self.src_idx = np.empty(0, dtype=np.int64)
        self._sources = []
        self.root = QtWidgets.QVBoxLayout(self)
        bar = QtWidgets.QHBoxLayout()
        bar.addWidget(QtWidgets.QLabel("Datos:"))
        self.source = QtWidgets.QComboBox()
        self.source.setMinimumWidth(260)
        bar.addWidget(self.source)
        b = QtWidgets.QPushButton("Recargar fuentes")
        b.setToolTip("Actualiza la lista de capas y la selección del editor")
        b.clicked.connect(lambda: self.refresh_sources(keep=True))
        bar.addWidget(b)
        bar.addWidget(QtWidgets.QLabel("  Ratón:"))
        self.mouse = QtWidgets.QComboBox()
        self.mouse.addItems(["Rectángulo", "Lazo", "Navegar"])
        self.mouse.currentIndexChanged.connect(self._mouse_mode)
        bar.addWidget(self.mouse)
        self.move_chk = QtWidgets.QCheckBox("Mover pulsos al crear capas")
        self.move_chk.setToolTip("Si está marcado, los pulsos salen de las demás capas estáticas")
        bar.addWidget(self.move_chk)
        bar.addStretch(1)
        self.info = QtWidgets.QLabel("")
        bar.addWidget(self.info)
        self.root.addLayout(bar)
        self.plots: list[SelectablePlot] = []

    # ------------------------------------------------------------- fuentes
    def refresh_sources(self, keep: bool = False, default: int | None = None):
        cur = self.source.currentText() if keep else None
        self._sources = self.main._pri_sources()
        self.source.blockSignals(True)
        self.source.clear()
        for lab, _ in self._sources:
            self.source.addItem(lab)
        i = self.source.findText(cur) if cur else -1
        if i < 0:
            i = default if default is not None else self._default_source()
        self.source.setCurrentIndex(max(0, i))
        self.source.blockSignals(False)

    def _default_source(self) -> int:
        if self.main.selection.size:
            return 0
        if self.main.prj.ws.current is not None:
            return next((i for i, (lab, _) in enumerate(self._sources) if lab.startswith("Capa actual")), 0)
        return next((i for i, (lab, _) in enumerate(self._sources) if "RAW" in lab), 0)

    def indices(self) -> np.ndarray:
        i = self.source.currentIndex()
        if i < 0 or i >= len(self._sources):
            return np.empty(0, dtype=np.int64)
        idx = np.unique(np.asarray(self._sources[i][1](), dtype=np.int64))
        self.src_idx = idx
        return idx

    def require(self, n: int = 3, params=("toa",)) -> np.ndarray | None:
        idx = self.indices()
        if idx.size < n:
            error_box(self, self.TITLE, f"Hacen falta al menos {n} pulsos en «{self.source.currentText()}»")
            return None
        pdw = self.main.prj.pdw
        miss = [p for p in params if not pdw.has(p)]
        if miss:
            error_box(self, self.TITLE, "La captura no tiene " + ", ".join(m.upper() for m in miss))
            return None
        return idx

    def v(self, name: str, idx: np.ndarray) -> np.ndarray:
        return np.asarray(self.main.prj.pdw.values(name, idx), dtype=float)

    # ---------------------------------------------------------------- ratón
    def register_plot(self, p: SelectablePlot) -> SelectablePlot:
        self.plots.append(p)
        p.regionSelected.connect(self.main.on_region)
        p.pdw_fn = lambda: self.main.prj.pdw if self.main.prj is not None else None
        p.set_mode([MODE_RECT, MODE_LASSO, MODE_NAV][self.mouse.currentIndex()])
        return p

    def _mouse_mode(self, i):
        for p in self.plots:
            p.set_mode([MODE_RECT, MODE_LASSO, MODE_NAV][i])

    def selection_changed(self, sel: np.ndarray):
        for p in self.plots:
            if p.drawn:
                p.show_selection(sel)

    # --------------------------------------------------------------- salidas
    def make_layer(self, name: str, idx: np.ndarray, note: str = ""):
        idx = np.asarray(idx, dtype=np.int64)
        if idx.size == 0:
            error_box(self, self.TITLE, "No hay pulsos para crear la capa")
            return None
        name, ok = QtWidgets.QInputDialog.getText(self, "Crear capa", "Nombre:", text=name)
        if not ok:
            return None
        return self.main.layer_from_indices(name.strip() or "Capa", idx, f"{self.TITLE}: {note}",
                                            move=self.move_chk.isChecked())

    def store(self, kind: str, summary: dict):
        entry = {"tipo": kind, "datos": self.source.currentText(), "npulsos": int(self.src_idx.size),
                 "fecha": datetime.now().isoformat(timespec="seconds"), **summary}
        self.main.store_result(entry)

    def set_info(self, text: str):
        self.info.setText(text)
