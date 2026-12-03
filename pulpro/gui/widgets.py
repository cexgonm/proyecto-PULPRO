"""Componentes gráficos comunes: vista con selección por rectángulo y lazo."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from matplotlib.path import Path as MplPath
from PySide6 import QtCore, QtGui, QtWidgets

Qt = QtCore.Qt

PLOT_BG = "#14161a"
PLOT_FG = "#c8ccd2"
SEL_COLOR = "#ffff00"

pg.setConfigOptions(antialias=False, background=PLOT_BG, foreground=PLOT_FG, useNumba=False)

MODE_NAV, MODE_RECT, MODE_LASSO = "navegar", "rect", "lazo"


class SelViewBox(pg.ViewBox):
    """ViewBox que, en modo selección, dibuja un rectángulo o un lazo con el ratón.

    Al soltar emite ``sigRegion(polígono Nx2 en coordenadas de datos, modificadores)``.
    En modo navegar se comporta como un ViewBox normal (arrastrar = desplazar,
    rueda = zoom). El botón derecho siempre abre el menú contextual.
    """

    sigRegion = QtCore.Signal(object, object)

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = MODE_NAV
        self._pts: list[QtCore.QPointF] = []
        self._overlay = QtWidgets.QGraphicsPathItem()
        pen = QtGui.QPen(QtGui.QColor(SEL_COLOR))
        pen.setCosmetic(True)
        pen.setWidth(1)
        pen.setStyle(Qt.DashLine)
        self._overlay.setPen(pen)
        self._overlay.setBrush(QtGui.QColor(255, 255, 0, 30))
        self._overlay.setZValue(1e9)
        self.addItem(self._overlay, ignoreBounds=True)

    def set_mode(self, mode: str) -> None:
        self.mode = mode
        self.setMouseEnabled(x=True, y=True)

    def mouseDragEvent(self, ev, axis=None):
        if self.mode == MODE_NAV or ev.button() != Qt.LeftButton or axis is not None:
            return super().mouseDragEvent(ev, axis)
        ev.accept()
        cur = self.mapSceneToView(ev.scenePos())
        if ev.isStart():
            self._pts = [self.mapSceneToView(ev.buttonDownScenePos())]
        if self.mode == MODE_RECT:
            a = self._pts[0]
            self._pts = [a, QtCore.QPointF(cur.x(), a.y()), cur, QtCore.QPointF(a.x(), cur.y())]
        else:
            self._pts.append(cur)
        path = QtGui.QPainterPath()
        path.addPolygon(QtGui.QPolygonF(self._pts))
        path.closeSubpath()
        self._overlay.setPath(path)
        if ev.isFinish():
            poly = np.array([[p.x(), p.y()] for p in self._pts])
            self._overlay.setPath(QtGui.QPainterPath())
            self._pts = []
            if poly.shape[0] >= 3:
                self.sigRegion.emit(poly, ev.modifiers())


def points_in_polygon(x: np.ndarray, y: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Máscara de los puntos (x, y) dentro del polígono (bordes incluidos)."""
    if x.size == 0:
        return np.zeros(0, dtype=bool)
    xmin, ymin = poly.min(axis=0)
    xmax, ymax = poly.max(axis=0)
    box = (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
    if poly.shape[0] == 4 and _is_axis_rect(poly):
        return box
    out = np.zeros(x.size, dtype=bool)
    if box.any():
        pts = np.column_stack([x[box], y[box]])
        out[box] = MplPath(poly).contains_points(pts, radius=1e-12)
    return out


def _is_axis_rect(poly: np.ndarray) -> bool:
    xs, ys = np.unique(poly[:, 0]), np.unique(poly[:, 1])
    return xs.size <= 2 and ys.size <= 2


def plain_axes(plot) -> None:
    """Desactiva el reescalado automático con prefijos SI (evita ejes «×0,001»)."""
    for name in ("left", "bottom"):
        plot.getAxis(name).enableAutoSIPrefix(False)


def qcolor(hexstr: str, alpha: float = 1.0) -> QtGui.QColor:
    c = QtGui.QColor(hexstr)
    c.setAlphaF(max(0.0, min(1.0, alpha)))
    return c


def color_icon(hexstr: str, size: int = 14) -> QtGui.QIcon:
    pm = QtGui.QPixmap(size, size)
    pm.fill(QtGui.QColor(hexstr))
    return QtGui.QIcon(pm)


def busy(fn):
    """Decorador: muestra el cursor de espera mientras se ejecuta la función."""
    def wrapper(*args, **kwargs):
        QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
        try:
            return fn(*args, **kwargs)
        finally:
            QtWidgets.QApplication.restoreOverrideCursor()
    wrapper.__name__ = fn.__name__
    wrapper.__doc__ = fn.__doc__
    return wrapper


def error_box(parent, title: str, exc: Exception | str) -> None:
    QtWidgets.QMessageBox.warning(parent, title, str(exc))


def ttc_ticks():
    return [[(-1, "¿?"), (0, "ESP"), (1, "CW"), (2, "FASE"), (3, "FREC")]]


def ask_signal_mode(parent, sig, allow_none: bool = True):
    """Dónde grabar la señal I/Q y AM de un NG-PDW.

    Devuelve "interno" (dentro del NG-PDW), "externo" (fichero aparte .ngiq), None (sin señal)
    o False (cancelar).
    """
    box = QtWidgets.QMessageBox(parent)
    box.setWindowTitle("Grabar NG-PDW con señal")
    box.setIcon(QtWidgets.QMessageBox.Question)
    box.setText(f"La captura tiene señal asociada:\n{sig.describe()}\n\n"
                "¿Dónde se graban los segmentos I/Q y AM que contienen los pulsos?")
    box.setInformativeText("Dentro del NG-PDW: un solo fichero, cómodo para extractos que se comparten.\n"
                           "Fichero aparte (.ngiq): para grabaciones completas; los pulsos se pueden mover "
                           "sin la señal.")
    b_in = box.addButton("Dentro del NG-PDW", QtWidgets.QMessageBox.AcceptRole)
    b_ext = box.addButton("Fichero aparte (.ngiq)", QtWidgets.QMessageBox.AcceptRole)
    b_no = box.addButton("Sin señal", QtWidgets.QMessageBox.NoRole) if allow_none else None
    box.addButton("Cancelar", QtWidgets.QMessageBox.RejectRole)
    box.setDefaultButton(b_in)
    box.exec()
    c = box.clickedButton()
    if c is b_in:
        return "interno"
    if c is b_ext:
        return "externo"
    if b_no is not None and c is b_no:
        return None
    return False


# ===================================================== capturas grandes: dibujo por celdas de pantalla
ITEM_LOD = 50_000            # puntos de un trazo a partir de los cuales solo se dibuja lo visible por celdas


def thin(x: np.ndarray, y: np.ndarray, xr, yr, w: int, h: int, cell: float = 1.0,
         sorted_x: bool | None = None) -> np.ndarray:
    """Índices de los puntos visibles en la vista, uno por celda de ``cell`` píxeles (el primero en el
    orden). Con celdas del tamaño del símbolo el dibujo es igual que con todos los puntos.

    Si ``x`` está ordenado (TOA o nº de pulso), el tramo visible y las columnas se calculan con
    búsquedas binarias: un zoom en X sobre decenas de millones de puntos cuesta milisegundos.
    """
    x0, x1 = float(xr[0]), float(xr[1])
    y0, y1 = float(yr[0]), float(yr[1])
    n = x.size
    if n == 0 or x1 <= x0 or y1 <= y0:
        return np.empty(0, dtype=np.int64)
    cw, ch = max(1, int(w / max(cell, 1.0))), max(1, int(h / max(cell, 1.0)))
    if sorted_x is None:
        sorted_x = n > 1 and x[0] <= x[n // 2] <= x[-1] and bool(np.all(x[1:] >= x[:-1]))
    if sorted_x:
        i0 = int(np.searchsorted(x, x0, side="left"))
        i1 = int(np.searchsorted(x, x1, side="right"))
        sorted_x = (i1 - i0) < 0.6 * n                     # vista casi completa: el camino general es más rápido
    if sorted_x:
        xs, ys = x[i0:i1], y[i0:i1]
        ym = (ys >= y0) & (ys <= y1)
        if int(ym.sum()) <= max(cw * ch // 8, 5_000):
            return i0 + np.flatnonzero(ym)
        cuts = np.searchsorted(xs, x0 + (x1 - x0) * np.arange(1, cw) / cw)
        col = np.repeat(np.arange(cw, dtype=np.int64), np.diff(np.concatenate(([0], cuts, [xs.size]))))
        sel = np.flatnonzero(ym)
        py = ((ys[sel] - y0) * ((ch - 1) / (y1 - y0))).astype(np.int64)
        key = col[sel] * ch + py
        vis = i0 + sel
    else:
        vis = np.flatnonzero((x >= x0) & (x <= x1) & (y >= y0) & (y <= y1))
        if vis.size <= max(cw * ch // 8, 5_000):
            return vis
        xv, yv = (x, y) if vis.size == n else (x[vis], y[vis])
        px = ((xv - x0) * ((cw - 1) / (x1 - x0))).astype(np.int64)
        py = ((yv - y0) * ((ch - 1) / (y1 - y0))).astype(np.int64)
        key = px * ch + py
    np.clip(key, 0, cw * ch - 1, out=key)
    first = np.full(cw * ch, -1, dtype=np.int64)
    first[key[::-1]] = vis[::-1]                      # con índices repetidos gana la última escritura: el primero
    out = first[first >= 0]
    out.sort()
    return out


def view_of(vb) -> tuple:
    xr, yr = vb.viewRange()
    w, h = int(vb.width()), int(vb.height())
    if w < 50 or h < 20:
        w, h = 1600, 500
    return xr, yr, w, h


def bounds_of(arrs) -> tuple[float, float]:
    lo = [float(np.min(a)) for a in arrs if np.size(a)]
    hi = [float(np.max(a)) for a in arrs if np.size(a)]
    if not lo:
        return 0.0, 1.0
    a, b = min(lo), max(hi)
    return (a - 0.5, b + 0.5) if a == b else (a, b)


class LodManager(QtCore.QObject):
    """Trazos de dispersión de un ViewBox que, si son grandes, solo dibujan lo visible por celdas y se
    recalculan al hacer zoom o desplazar (pyqtgraph tarda ~20 µs por punto dibujado)."""

    def __init__(self, vb, parent=None):
        super().__init__(parent)
        self.vb = vb
        self.items: list = []
        self.timer = QtCore.QTimer(self)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.apply)
        vb.sigRangeChanged.connect(lambda *_a: self.items and self.timer.start(60))

    def clear(self):
        self.items = []

    @property
    def active(self) -> bool:
        return bool(self.items)

    def add(self, item, x, y, size: float = 5.0, full_view: bool = True) -> None:
        if np.size(x) <= ITEM_LOD:
            item.setData(x, y)
            return
        self.items.append((item, x, y, size))
        if full_view:                                  # vista aún sin fijar: la de todos los datos
            xr, yr = bounds_of([x]), bounds_of([y])
            _xr, _yr, w, h = view_of(self.vb)
            k = thin(x, y, xr, yr, w, h, size * 0.7)
        else:
            k = thin(x, y, *view_of(self.vb), size * 0.7)
        item.setData(x[k], y[k])

    def apply(self) -> None:
        v = view_of(self.vb)
        for item, x, y, size in self.items:
            k = thin(x, y, *v, size * 0.7)
            item.setData(x[k], y[k])

    def points(self, x, y, size: float = 9.0):
        """Puntos (p. ej. la selección) reducidos a lo visible si hay trazos grandes."""
        if not self.items or np.size(x) <= ITEM_LOD:
            return x, y
        k = thin(x, y, *view_of(self.vb), size * 0.7)
        return x[k], y[k]
