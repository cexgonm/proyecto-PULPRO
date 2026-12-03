"""Representación polar AOA–amplitud (o AOA–otro descriptor).

El ángulo es el AOA (grados) y el radio la amplitud (PA) u otro descriptor.
Cada capa visible se dibuja con su color, símbolo y tamaño, igual que en las
gráficas cartesianas, y se puede seleccionar con rectángulo o lazo.

Convenciones de ángulo:
    * Rumbo: 0º arriba (norte), sentido horario (la habitual en ELINT/ESM).
    * Trigonométrica: 0º a la derecha, sentido antihorario.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pulpro.core.pdw import LABELS
from pulpro.gui.widgets import LodManager, PLOT_FG, SEL_COLOR, SelViewBox, points_in_polygon, qcolor

Qt = QtCore.Qt

RADIUS_PARAMS = ["pa", "pw", "pf", "pbw", "dtoa"]
DB_RANGE = 60.0          # dB que se representan por debajo del máximo en escala logarítmica


def layer_draw_order(ws):
    """Capas a dibujar, de abajo a arriba: sistema primero y luego la de mayor prioridad encima."""
    layers = ws.selectable_layers()
    system = [l for l in layers if l.is_system]
    user = [l for l in layers if not l.is_system][::-1]
    return system + user


class PolarView(QtWidgets.QWidget):
    """Emite ``regionSelected(índices RAW, modificadores)`` igual que ``PlotArea``."""

    regionSelected = QtCore.Signal(object, object)
    hovered = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.prj = None
        self.selection = np.empty(0, dtype=np.int64)
        self.size_scale = 1.0
        self.time_window: tuple[float, float] | None = None
        self.drawn: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []   # (x, y, índices RAW)
        self._rmax = 1.0
        self._floor = 0.0

        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(4, 4, 4, 4)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Radio:"))
        self.radius = QtWidgets.QComboBox()
        self.radius.currentIndexChanged.connect(lambda *_: self.redraw(autorange=True))
        h.addWidget(self.radius)
        self.scale = QtWidgets.QComboBox()
        self.scale.addItems(["Lineal", "dB (20·log10)"])
        self.scale.setToolTip(f"En dB se muestran los {DB_RANGE:.0f} dB por debajo del máximo")
        self.scale.currentIndexChanged.connect(lambda *_: self.redraw(autorange=True))
        h.addWidget(self.scale)
        h.addWidget(QtWidgets.QLabel("  Ángulo:"))
        self.conv = QtWidgets.QComboBox()
        self.conv.addItems(["Rumbo (0º arriba, horario)", "Trigonométrico (0º derecha, antihorario)"])
        self.conv.currentIndexChanged.connect(lambda *_: self.redraw(autorange=True))
        h.addWidget(self.conv)
        self.only_window = QtWidgets.QCheckBox("Solo el intervalo de TOA visible")
        self.only_window.setToolTip("Representa solo los pulsos cuyo TOA está dentro del zoom de las gráficas")
        self.only_window.toggled.connect(lambda *_: self.redraw())
        h.addWidget(self.only_window)
        h.addStretch(1)
        self.info = QtWidgets.QLabel("")
        h.addWidget(self.info)
        v.addLayout(h)

        self.vb = SelViewBox()
        self.vb.setAspectLocked(True)
        self.vb.sigRegion.connect(self._on_region)
        self.pw = pg.PlotWidget(viewBox=self.vb)
        self.pw.hideAxis("left")
        self.pw.hideAxis("bottom")
        self.pw.setMenuEnabled(True)
        v.addWidget(self.pw, 1)
        self.sel_item = pg.ScatterPlotItem(pen=pg.mkPen(SEL_COLOR, width=1.2), brush=None, size=9, symbol="o")
        self.lod = LodManager(self.vb, self)
        self._proxy = pg.SignalProxy(self.pw.scene().sigMouseMoved, rateLimit=30, slot=self._on_move)
        self._win_timer = QtCore.QTimer(self)
        self._win_timer.setSingleShot(True)
        self._win_timer.setInterval(200)
        self._win_timer.timeout.connect(lambda: self.redraw())

    # ----------------------------------------------------------------- config
    def set_project(self, prj) -> None:
        self.prj = prj
        self.selection = np.empty(0, dtype=np.int64)
        cur = self.radius.currentData()
        self.radius.blockSignals(True)
        self.radius.clear()
        for p in RADIUS_PARAMS:
            if prj.pdw.has(p):
                self.radius.addItem(LABELS.get(p, p), p)
        i = self.radius.findData(cur if cur else "pa")
        self.radius.setCurrentIndex(max(i, 0))
        self.radius.blockSignals(False)
        self.redraw(autorange=True)

    def set_mode(self, mode: str) -> None:
        self.vb.set_mode(mode)

    def set_time_window(self, rng: tuple[float, float] | None) -> None:
        self.time_window = rng
        if self.only_window.isChecked() and self.isVisible():
            self._win_timer.start()

    # ---------------------------------------------------------------- geometría
    def _bearing(self) -> bool:
        return self.conv.currentIndex() == 0

    def _radius_values(self, idx: np.ndarray) -> np.ndarray:
        p = self.radius.currentData() or "pa"
        r = np.asarray(self.prj.pdw.values(p, idx, local_dtoa=False), dtype=float)
        if self.scale.currentIndex() == 1:
            with np.errstate(divide="ignore", invalid="ignore"):
                r = 20.0 * np.log10(np.abs(r))
        return r

    def _xy(self, aoa_deg: np.ndarray, r: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        rr = np.clip(r - self._floor, 0.0, None)
        th = np.deg2rad(aoa_deg)
        if self._bearing():
            return rr * np.sin(th), rr * np.cos(th)
        return rr * np.cos(th), rr * np.sin(th)

    def _angle_of(self, x: float, y: float) -> float:
        a = np.degrees(np.arctan2(x, y)) if self._bearing() else np.degrees(np.arctan2(y, x))
        return float(a % 360.0)

    # ------------------------------------------------------------------ dibujo
    def _visible_indices(self, idx: np.ndarray) -> np.ndarray:
        if not (self.only_window.isChecked() and self.time_window):
            return idx
        toa = self.prj.pdw.get("toa")[idx]
        lo, hi = self.time_window
        return idx[(toa >= lo) & (toa <= hi)]

    def redraw(self, autorange: bool = False) -> None:
        self.pw.clear()
        self.drawn = []
        self.lod.clear()
        if self.prj is None or not self.prj.pdw.has("aoa"):
            self.info.setText("La captura no tiene AOA" if self.prj is not None else "")
            return
        ws = self.prj.ws
        order = layer_draw_order(ws)
        per_layer = []
        all_r = []
        for lay in order:
            idx = self._visible_indices(ws.indices(lay.id))
            if idx.size == 0:
                continue
            a = np.asarray(self.prj.pdw.values("aoa", idx), dtype=float)
            r = self._radius_values(idx)
            ok = np.isfinite(a) & np.isfinite(r)
            per_layer.append((lay, a[ok], r[ok], idx[ok]))
            all_r.append(r[ok])
        rv = np.concatenate(all_r) if all_r else np.empty(0)
        if rv.size:
            top = float(np.max(rv))
            if self.scale.currentIndex() == 1:
                self._floor = top - DB_RANGE
            else:
                self._floor = min(0.0, float(np.min(rv)))
            self._rmax = max(top - self._floor, 1e-12)
        else:
            self._floor, self._rmax = 0.0, 1.0
        self._draw_grid()
        for z, (lay, a, r, ii) in enumerate(per_layer):
            x, y = self._xy(a, r)
            size = max(1.0, lay.size * self.size_scale)
            it = pg.ScatterPlotItem(pen=None, symbol=lay.symbol, size=size,
                                    brush=qcolor(lay.color, lay.alpha), name=lay.name)
            it.setZValue(10 + z)
            self.pw.addItem(it)
            self.lod.add(it, x, y, size, full_view=autorange)
            self.drawn.append((x, y, ii))
        n = int(sum(d[2].size for d in self.drawn))
        self.sel_item.setZValue(10_000)
        self.pw.addItem(self.sel_item)
        self._draw_selection()
        rlab = LABELS.get(self.radius.currentData() or "pa", "")
        if self.scale.currentIndex() == 1:
            rlab += " en dB"
        self.info.setText(f"{n} PDWs · radio: {rlab} · seleccionados: {self.selection.size}")
        if autorange:
            m = self._rmax * 1.15
            self.vb.setRange(xRange=(-m, m), yRange=(-m, m), padding=0)

    def _draw_grid(self) -> None:
        pen = pg.mkPen(QtGui.QColor(PLOT_FG).darker(220), width=1)
        pen_axis = pg.mkPen(QtGui.QColor(PLOT_FG).darker(160), width=1)
        rmax = self._rmax
        t = np.linspace(0, 2 * np.pi, 361)
        db = self.scale.currentIndex() == 1
        nrings = 4
        for k in range(1, nrings + 1):
            rr = rmax * k / nrings
            c = pg.PlotCurveItem(rr * np.cos(t), rr * np.sin(t), pen=pen_axis if k == nrings else pen)
            c.setZValue(-10)
            self.pw.addItem(c, ignoreBounds=True)
            val = rr + self._floor
            txt = pg.TextItem(f"{val:.3g}{' dB' if db else ''}", color=PLOT_FG, anchor=(0, 1))
            lx, ly = self._xy(np.array([15.0]), np.array([val]))
            txt.setPos(lx[0], ly[0])
            txt.setZValue(-9)
            self.pw.addItem(txt, ignoreBounds=True)
        for deg in range(0, 360, 30):
            x, y = self._xy(np.array([float(deg)]), np.array([rmax + self._floor]))
            ln = pg.PlotCurveItem([0, x[0]], [0, y[0]], pen=pen)
            ln.setZValue(-10)
            self.pw.addItem(ln, ignoreBounds=True)
            lab = pg.TextItem(f"{deg}º", color=PLOT_FG, anchor=(0.5, 0.5))
            lab.setPos(x[0] * 1.08, y[0] * 1.08)
            lab.setZValue(-9)
            self.pw.addItem(lab, ignoreBounds=True)

    # --------------------------------------------------------------- selección
    def set_selection(self, idx: np.ndarray) -> None:
        self.selection = np.asarray(idx, dtype=np.int64)
        self._draw_selection()
        txt = self.info.text()
        if "seleccionados:" in txt:
            self.info.setText(txt.rsplit("seleccionados:", 1)[0] + f"seleccionados: {self.selection.size}")

    def _draw_selection(self) -> None:
        if self.selection.size == 0:
            self.sel_item.setData([], [])
            return
        xs, ys = [], []
        for x, y, ii in self.drawn:
            m = np.isin(ii, self.selection)
            if m.any():
                xs.append(x[m])
                ys.append(y[m])
        if xs:
            self.sel_item.setData(*self.lod.points(np.concatenate(xs), np.concatenate(ys)))
        else:
            self.sel_item.setData([], [])

    def _on_region(self, poly: np.ndarray, mods) -> None:
        parts = [ii[points_in_polygon(x, y, poly)] for x, y, ii in self.drawn]
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        self.regionSelected.emit(idx, mods)

    def _on_move(self, evt) -> None:
        pos = evt[0]
        if self.prj is None or not self.pw.sceneBoundingRect().contains(pos):
            return
        p = self.vb.mapSceneToView(pos)
        r = float(np.hypot(p.x(), p.y())) + self._floor
        unit = " dB" if self.scale.currentIndex() == 1 else ""
        self.hovered.emit(f"AOA = {self._angle_of(p.x(), p.y()):.1f}º    "
                          f"{LABELS.get(self.radius.currentData() or 'pa', '')} = {r:.4g}{unit}")

    def view_all(self) -> None:
        m = self._rmax * 1.15
        self.vb.setRange(xRange=(-m, m), yRange=(-m, m), padding=0)
