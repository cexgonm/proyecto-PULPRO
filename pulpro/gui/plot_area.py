"""Zona de gráficas del editor: 1 a 6 gráficas apiladas con el eje X enlazado.

Equivale a la ventana de "Análisis Radar" de SITRADISER (TOA-DTOA, TOA-PA,
TOA-PW, TOA-PF...) pero dibujando cada capa visible con su color y
permitiendo seleccionar con rectángulo o lazo en cualquiera de las gráficas.

Capturas grandes (fase 3d): cuando una gráfica tiene más de ``LOD_LIMIT`` puntos solo se dibujan
los que caen dentro de la vista y, de ellos, uno por píxel ocupado de la pantalla (el resultado
visual es el mismo). Se recalcula al hacer zoom o desplazar. La selección con rectángulo o lazo,
las capas y los análisis siguen usando todos los pulsos.
"""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.core.pdw import LABELS
from pulpro.gui.pulse_cursor import Panel, PulseCursor
from pulpro.gui.widgets import (SEL_COLOR, SelViewBox, plain_axes, points_in_polygon, qcolor, thin,
                                ttc_ticks)

X_PARAMS = ["toa", "dtoa", "pw", "pf", "aoa", "pa", "npulso"]
Y_PARAMS = ["dtoa", "pa", "pw", "pf", "aoa", "mop", "ttc", "pbw", "snr", "chan", "imod", "toa"]
MAX_PLOTS = 6
LOD_LIMIT = 150_000          # puntos por gráfica a partir de los cuales se dibuja por píxel


class PlotArea(QtWidgets.QWidget):
    """Emite ``regionSelected(índices RAW, modificadores)`` al terminar un rectángulo o lazo."""

    regionSelected = QtCore.Signal(object, object)
    hovered = QtCore.Signal(str)
    xRangeChanged = QtCore.Signal(object)       # (mín, máx) del eje X común

    def __init__(self, parent=None):
        super().__init__(parent)
        self.glw = pg.GraphicsLayoutWidget()
        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(self.glw)
        self.prj = None
        self.x_param = "toa"
        self.y_params: list[str] = ["dtoa"]
        self.local_dtoa = False
        self.size_scale = 1.0
        self.mode = "navegar"
        self.selection = np.empty(0, dtype=np.int64)
        self.plots: list[pg.PlotItem] = []
        self.vbs: list[SelViewBox] = []
        # Por gráfica: lista de (capa_id, x, y, índices RAW) dibujados.
        self.drawn: list[list[tuple[str, np.ndarray, np.ndarray, np.ndarray]]] = []
        self.sel_items: list[pg.PlotDataItem] = []
        self.lod_items: list[list[pg.PlotDataItem]] = []
        self.lod_on: list[bool] = []
        self._lod_cache: dict[int, dict] = {}
        self.shown = 0
        self._timers: dict[int, QtCore.QTimer] = {}
        self._proxy = None
        self._names: dict[str, str] = {}
        # Cursor de pulso: clic → datos del pulso; ← → pulso a pulso (Mejora de PULPRO).
        self.cursor = PulseCursor(self.panels, lambda: self.prj.pdw if self.prj is not None else None, self)
        self.cursor.attach(self.glw)

    # ----------------------------------------------------------------- config
    def set_project(self, prj, draw: bool = True) -> None:
        self.prj = prj
        avail = set(prj.pdw.available())
        self.y_params = [p for p in self.y_params if p in avail] or ["dtoa"]
        if self.x_param not in avail:
            self.x_param = "toa"
        self.selection = np.empty(0, dtype=np.int64)
        self.cursor.raw = -1
        if draw:
            self.rebuild()

    def configure(self, x_param: str | None = None, y_params: list[str] | None = None,
                  local_dtoa: bool | None = None) -> None:
        if x_param:
            self.x_param = x_param
        if y_params is not None:
            self.y_params = y_params[:MAX_PLOTS] or ["dtoa"]
        if local_dtoa is not None:
            self.local_dtoa = local_dtoa
        self.rebuild()

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        for vb in self.vbs:
            vb.set_mode(mode)

    # ------------------------------------------------------------- construcción
    def rebuild(self) -> None:
        """Reconstruye las gráficas (cuando cambian los ejes) y redibuja."""
        self.glw.clear()
        self.plots, self.vbs, self.sel_items = [], [], []
        if self.prj is None:
            return
        n = len(self.y_params)
        for i, yp in enumerate(self.y_params):
            vb = SelViewBox()
            vb.set_mode(self.mode)
            vb.sigRegion.connect(lambda poly, mods, j=i: self._on_region(j, poly, mods))
            pl = self.glw.addPlot(row=i, col=0, viewBox=vb)
            pl.showGrid(x=True, y=True, alpha=0.25)
            plain_axes(pl)
            pl.setLabel("left", LABELS.get(yp, yp))
            if i == n - 1:
                pl.setLabel("bottom", LABELS.get(self.x_param, self.x_param))
            if i > 0:
                pl.setXLink(self.plots[0])
            if yp in ("ttc", "mop"):
                pl.getAxis("left").setTicks(ttc_ticks())
            pl.setMenuEnabled(True)
            vb.sigRangeChanged.connect(lambda *_a, j=i: self._schedule_lod(j))
            self.plots.append(pl)
            self.vbs.append(vb)
        if self.plots:
            self.plots[0].sigXRangeChanged.connect(lambda _vb, rng: self.xRangeChanged.emit(tuple(rng)))
            self._proxy = pg.SignalProxy(self.glw.scene().sigMouseMoved, rateLimit=30, slot=self._on_move)
        self.redraw(autorange=True)

    def _values(self, param: str, idx: np.ndarray) -> np.ndarray:
        pdw = self.prj.pdw
        if idx.size == len(pdw) and (param != "dtoa" or not self.local_dtoa):
            v = pdw.get(param)                                  # toda la captura: sin copiar
        else:
            v = pdw.values(param, idx, local_dtoa=self.local_dtoa)
        if param == "ttc":
            v = np.floor(v / 10.0)
        return v

    def redraw(self, autorange: bool = False) -> None:
        """Redibuja las capas visibles (sin reconstruir los ejes)."""
        if self.prj is None or not self.plots:
            return
        ws = self.prj.ws
        layers = ws.selectable_layers()
        system = [l for l in layers if l.is_system]
        user = [l for l in layers if not l.is_system][::-1]          # mayor prioridad encima
        order = system + user
        self.drawn, self.lod_items, self.lod_on = [], [], []
        self._lod_cache: dict[int, dict] = {}
        xcache: dict[str, np.ndarray] = {}
        for pi, (pl, yp) in enumerate(zip(self.plots, self.y_params)):
            ranges = None if autorange else pl.getViewBox().viewRange()
            pl.clear()
            items, its = [], []
            for z, lay in enumerate(order):
                idx = ws.indices(lay.id)
                if idx.size == 0 or not (self.prj.pdw.has(self.x_param) and self.prj.pdw.has(yp)):
                    continue
                x = xcache.get(lay.id)
                if x is None:
                    x = xcache[lay.id] = self._values(self.x_param, idx)
                y = self._values(yp, idx)
                ok = np.isfinite(x) & np.isfinite(y)
                if ok.all():
                    xx, yy, ii = x, y, idx
                else:
                    xx, yy, ii = x[ok], y[ok], idx[ok]
                size = max(1.0, lay.size * self.size_scale)
                it = pg.PlotDataItem([], [], pen=None, symbol=lay.symbol, symbolSize=size, symbolPen=None,
                                     symbolBrush=qcolor(lay.color, lay.alpha), name=lay.name)
                it.setZValue(z)
                pl.addItem(it)
                items.append((lay.id, xx, yy, ii))
                self._names[lay.id] = lay.name
                its.append(it)
            self.drawn.append(items)
            self.lod_items.append(its)
            lod = sum(t[1].size for t in items) > LOD_LIMIT
            self.lod_on.append(lod)
            sel = pg.PlotDataItem([], [], pen=None, symbol="o", symbolSize=9, symbolBrush=None,
                                  symbolPen=pg.mkPen(SEL_COLOR, width=1.2))
            sel.setZValue(10_000)
            pl.addItem(sel)
            self.sel_items.append(sel)
            vb = pl.getViewBox()
            if not lod:
                for it, (_lid, xx, yy, _ii) in zip(its, items):
                    it.setData(xx, yy)
            vb.blockSignals(True)
            if ranges is not None:
                vb.setRange(xRange=ranges[0], yRange=ranges[1], padding=0)
            elif lod:
                vb.disableAutoRange()
                xr, yr = _bounds([t[1] for t in items]), _bounds([t[2] for t in items])
                vb.setRange(xRange=xr, yRange=yr, padding=0.04)
            else:
                vb.enableAutoRange()
                vb.autoRange(padding=0.06)
            vb.blockSignals(False)
            if lod:
                vb.disableAutoRange()
                self._apply_lod(pi)
        self._draw_selection()
        self._update_title()
        self.cursor.refresh()

    def panels(self) -> list[Panel]:
        """Gráficas para el cursor de pulso."""
        xl = LABELS.get(self.x_param, self.x_param)
        return [Panel(pl, [(x, y, ii, self._names.get(lid, "")) for lid, x, y, ii in items], self.x_param, yp, xl,
                      LABELS.get(yp, yp))
                for pl, yp, items in zip(self.plots, self.y_params, self.drawn)]

    # --------------------------------------------------- dibujo por píxel (LOD)
    def _schedule_lod(self, pi: int) -> None:
        if pi >= len(self.lod_on) or not self.lod_on[pi]:
            return
        t = self._timers.get(pi)
        if t is None:
            t = self._timers[pi] = QtCore.QTimer(self)
            t.setSingleShot(True)
            t.timeout.connect(lambda j=pi: (self._apply_lod(j), self._draw_selection(j), self._update_title()))
        t.start(60)

    def _view(self, pi: int):
        vb = self.plots[pi].getViewBox()
        xr, yr = vb.viewRange()
        w, h = int(vb.width()), int(vb.height())
        if w < 50 or h < 20:
            w, h = 1600, 400
        return xr, yr, w, h

    def _apply_lod(self, pi: int) -> None:
        if pi >= len(self.drawn):
            return
        xr, yr, w, h = self._view(pi)
        key = (round(xr[0], 6), round(xr[1], 6), round(yr[0], 6), round(yr[1], 6), w, h)
        cache = self._lod_cache.setdefault(pi, {})
        for j, (it, (_lid, x, y, _ii)) in enumerate(zip(self.lod_items[pi], self.drawn[pi])):
            hit = cache.get(j)
            if hit is not None and hit[0] == key:              # misma vista (p. ej. «Ver todo»): ya calculada
                k = hit[1]
            else:
                cell = 0.7 * float(it.opts.get("symbolSize", 5) or 5)
                k = thin(x, y, xr, yr, w, h, cell, sorted_x=self.x_param in ("toa", "npulso"))
                if hit is None:                                # se guarda la primera: la vista completa
                    cache[j] = (key, k)
            it.setData(x[k], y[k])

    def _update_title(self) -> None:
        if not self.plots or self.prj is None:
            return
        n = len(self.prj.pdw)
        txt = f"Total: {n:,}   Selección: {self.selection.size:,}".replace(",", ".")
        if any(self.lod_on):
            txt += "   (gráficas dibujadas por píxel: se ven todos, se dibuja uno por píxel)"
        self.plots[0].setTitle(txt, color="#9fc5ff", size="10pt")

    # -------------------------------------------------------------- selección
    def set_selection(self, idx: np.ndarray) -> None:
        self.selection = np.asarray(idx, dtype=np.int64)
        self._draw_selection()
        self._update_title()

    def _draw_selection(self, only: int | None = None) -> None:
        for pi, (items, sel) in enumerate(zip(self.drawn, self.sel_items)):
            if only is not None and pi != only:
                continue
            if self.selection.size == 0:
                sel.setData([], [])
                continue
            xs, ys = [], []
            for _lid, x, y, ii in items:
                m = np.isin(ii, self.selection, assume_unique=False)
                if m.any():
                    xs.append(x[m])
                    ys.append(y[m])
            if xs:
                x, y = np.concatenate(xs), np.concatenate(ys)
                if pi < len(self.lod_on) and self.lod_on[pi]:
                    xr, yr, w, h = self._view(pi)
                    k = thin(x, y, xr, yr, w, h, 6.0)
                    x, y = x[k], y[k]
                sel.setData(x, y)
            else:
                sel.setData([], [])

    def _on_region(self, plot_index: int, poly: np.ndarray, mods) -> None:
        if plot_index >= len(self.drawn):
            return
        parts = []
        for _lid, x, y, ii in self.drawn[plot_index]:
            m = points_in_polygon(x, y, poly)
            if m.any():
                parts.append(ii[m])
        idx = np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)
        self.regionSelected.emit(idx, mods)

    def _on_move(self, evt) -> None:
        pos = evt[0]
        for pl, yp in zip(self.plots, self.y_params):
            if pl.sceneBoundingRect().contains(pos):
                p = pl.getViewBox().mapSceneToView(pos)
                self.hovered.emit(f"{LABELS.get(self.x_param)} = {p.x():.6g}    {LABELS.get(yp)} = {p.y():.6g}")
                return

    def view_all(self) -> None:
        for pi, pl in enumerate(self.plots):
            if pi < len(self.lod_on) and self.lod_on[pi]:
                items = self.drawn[pi]
                pl.getViewBox().setRange(xRange=_bounds([t[1] for t in items]),
                                         yRange=_bounds([t[2] for t in items]), padding=0.04)
            else:
                pl.getViewBox().autoRange(padding=0.06)

    def x_range(self) -> tuple[float, float] | None:
        if not self.plots:
            return None
        return tuple(self.plots[0].getViewBox().viewRange()[0])


def _bounds(arrs) -> tuple[float, float]:
    lo = [float(np.min(a)) for a in arrs if a.size]
    hi = [float(np.max(a)) for a in arrs if a.size]
    if not lo:
        return 0.0, 1.0
    a, b = min(lo), max(hi)
    return (a - 0.5, b + 0.5) if a == b else (a, b)
