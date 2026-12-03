"""Cursor de pulso: clic sobre un pulso → ventanita con sus datos; ← → para ir pulso a pulso.

Mejora de PULPRO (SITRADISER solo mostraba las coordenadas del ratón). Funciona en las gráficas
apiladas del editor y en las de los análisis:

* **Clic** (botón izquierdo, sin arrastrar) cerca de un pulso: lo marca en todas las gráficas donde
  está dibujado y abre junto a él una ventanita con el nº de pulso, la capa, los valores de los
  ejes y el resto de descriptores del pulso. Un clic en una zona vacía la cierra.
* **← / →**: pulso anterior / siguiente en el orden del eje X de la gráfica donde se hizo clic
  (con TOA en el eje X es el orden temporal). **Mayús** salta de 10 en 10, **Re Pág / Av Pág** de
  100 en 100, **Inicio / Fin** van al primero / último y **Esc** cierra la ventanita. Si el pulso
  sale de la vista, la vista se desplaza para seguirlo.

Solo se recorren los pulsos dibujados (las capas visibles). La búsqueda usa todos los pulsos, no
solo los que se dibujan cuando la gráfica va por píxel, así que también vale con capturas grandes.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pulpro.core.pdw import LABELS, MOP_CODES

CUR_COLOR = "#ff4dff"
PICK_PX = 12                   # radio de captura del clic (píxeles)
INFO_PARAMS = ("toa", "dtoa", "pw", "pf", "pa", "aoa", "mop", "ttc", "pbw", "snr", "chan", "imod")
FMT = {"toa": ".3f", "dtoa": ".3f", "pw": ".3f", "pf": ".3f", "pbw": ".3f", "aoa": ".1f", "snr": ".1f",
       "pa": ".4g", "npulso": ".0f", "chan": ".0f", "imod": ".0f", "ttc": ".0f"}


@dataclass
class Panel:
    """Una gráfica: ``drawn`` = [(x, y, índices RAW, nombre de capa)] tal como se dibujan."""
    plot: pg.PlotItem
    drawn: list = field(default_factory=list)
    x_param: str | None = None
    y_param: str | None = None
    x_label: str = "X"
    y_label: str = "Y"


def fmt_value(param: str | None, v: float) -> str:
    if not np.isfinite(v):
        return "—"
    if param == "mop":
        return f"{MOP_CODES.get(int(v), int(v))} ({int(v)})"
    return format(float(v), FMT.get(param or "", ".6g"))


def _locate(ii: np.ndarray, r: int) -> int:
    """Posición de ``r`` en ``ii`` (−1 si no está). Los índices de capa suelen ir ordenados."""
    if ii.size == 0:
        return -1
    k = int(np.searchsorted(ii, r))
    if k < ii.size and ii[k] == r:
        return k
    hit = np.flatnonzero(ii == r)
    return int(hit[0]) if hit.size else -1


def _is_sorted(x: np.ndarray) -> bool:
    return x.size < 2 or bool(np.all(x[1:] >= x[:-1]))


class PulseCursor(QtCore.QObject):
    """Cursor de pulso sobre una o varias gráficas pyqtgraph.

    ``panels_fn()`` devuelve las :class:`Panel` actuales y ``pdw_fn()`` el PdwSet (o None); se
    consultan en cada uso, así que basta llamar a :meth:`refresh` tras redibujar.
    """

    pulseChanged = QtCore.Signal(int)          # índice RAW, −1 = ninguno

    def __init__(self, panels_fn: Callable[[], list[Panel]], pdw_fn: Callable, parent=None):
        super().__init__(parent)
        self.panels_fn = panels_fn
        self.pdw_fn = pdw_fn
        self.raw = -1
        self.active = 0
        self.marks: dict = {}                     # id(PlotItem) → (PlotItem, anillo, línea)
        self.info: QtWidgets.QLabel | None = None
        self._views: list = []
        self._sorted: dict = {}

    # ------------------------------------------------------------------ conexión
    def attach(self, view: QtWidgets.QGraphicsView) -> None:
        """Escucha los clics de la escena y el teclado de la vista (GraphicsLayoutWidget/PlotWidget)."""
        if view in self._views:
            return
        self._views.append(view)
        view.setFocusPolicy(QtCore.Qt.StrongFocus)
        view.scene().sigMouseClicked.connect(lambda ev, v=view: self._on_click(v, ev))
        view.installEventFilter(self)

    KEYS = (QtCore.Qt.Key_Right, QtCore.Qt.Key_Left, QtCore.Qt.Key_PageDown, QtCore.Qt.Key_PageUp,
            QtCore.Qt.Key_Home, QtCore.Qt.Key_End, QtCore.Qt.Key_Escape)

    def eventFilter(self, obj, ev) -> bool:
        if ev.type() == QtCore.QEvent.ShortcutOverride and self.raw >= 0 and ev.key() in self.KEYS:
            ev.accept()                       # con el cursor activo estas teclas son suyas, no de los atajos
            return True
        if ev.type() == QtCore.QEvent.KeyPress and self.raw >= 0:
            k, shift = ev.key(), bool(ev.modifiers() & QtCore.Qt.ShiftModifier)
            Q = QtCore.Qt
            step = {Q.Key_Right: 1, Q.Key_Left: -1, Q.Key_PageDown: 100, Q.Key_PageUp: -100}.get(k)
            if step is not None:
                self.step(step * (10 if shift and abs(step) == 1 else 1))
                return True
            if k in (Q.Key_Home, Q.Key_End):
                self.jump_end(k == Q.Key_End)
                return True
            if k == Q.Key_Escape:
                self.clear()
                return True
        return False

    # -------------------------------------------------------------------- clic
    def _on_click(self, view, ev) -> None:
        if ev.button() != QtCore.Qt.LeftButton or ev.double():
            return
        pos = ev.scenePos()
        for pi, p in enumerate(self.panels_fn()):
            vb = p.plot.getViewBox()
            if vb is None or vb.scene() is not view.scene() or not vb.sceneBoundingRect().contains(pos):
                continue
            pt = vb.mapSceneToView(pos)
            r = self.pick(p, pt.x(), pt.y())
            self.active = pi
            if r < 0:
                self.clear()
            else:
                self.set_pulse(r)
                view.setFocus(QtCore.Qt.MouseFocusReason)
            return

    def pick(self, p: Panel, x0: float, y0: float) -> int:
        """Pulso dibujado más cercano (en píxeles) a (x0, y0); −1 si no hay ninguno a PICK_PX."""
        vb = p.plot.getViewBox()
        pw, ph = vb.viewPixelSize()
        pw, ph = (pw or 1.0), (ph or 1.0)
        best, best_d = -1, PICK_PX ** 2
        for x, y, ii, _name in p.drawn:
            if x.size == 0:
                continue
            if self._sorted_x(x):
                a, b = np.searchsorted(x, [x0 - PICK_PX * pw, x0 + PICK_PX * pw])
                sl = slice(int(a), int(b))
                xs, ys, iis = x[sl], y[sl], ii[sl]
            else:
                m = np.abs(x - x0) <= PICK_PX * pw
                xs, ys, iis = x[m], y[m], ii[m]
            if xs.size == 0:
                continue
            d = ((xs - x0) / pw) ** 2 + ((ys - y0) / ph) ** 2
            k = int(np.nanargmin(d)) if np.isfinite(d).any() else -1
            if k >= 0 and d[k] <= best_d:
                best, best_d = int(iis[k]), float(d[k])
        return best

    def _sorted_x(self, x: np.ndarray) -> bool:
        key = (id(x), x.size)
        s = self._sorted.get(key)
        if s is None:
            if len(self._sorted) > 64:
                self._sorted.clear()
            s = self._sorted[key] = _is_sorted(x)
        return s

    # -------------------------------------------------------------- navegación
    def where(self, p: Panel, r: int):
        """(x, y, nombre de capa) del pulso ``r`` en la gráfica (la capa de encima), o None."""
        for x, y, ii, name in reversed(p.drawn):
            k = _locate(ii, r)
            if k >= 0:
                return float(x[k]), float(y[k]), name
        return None

    def _neighbor(self, p: Panel, x0: float, r0: int, forward: bool):
        """Siguiente (o anterior) pulso en orden (x, RAW) estricto."""
        best = None
        for x, _y, ii, _n in p.drawn:
            if x.size == 0:
                continue
            if self._sorted_x(x):
                lo, hi = int(np.searchsorted(x, x0, "left")), int(np.searchsorted(x, x0, "right"))
                tie = ii[lo:hi]
                cand = None
                if forward:
                    t = tie[tie > r0]
                    if t.size:
                        cand = (x0, int(t.min()))
                    elif hi < x.size:
                        j = int(np.searchsorted(x, x[hi], "right"))
                        cand = (float(x[hi]), int(ii[hi:j].min()))
                else:
                    t = tie[tie < r0]
                    if t.size:
                        cand = (x0, int(t.max()))
                    elif lo > 0:
                        j = int(np.searchsorted(x, x[lo - 1], "left"))
                        cand = (float(x[lo - 1]), int(ii[j:lo].max()))
            else:
                ok = np.isfinite(x)
                m = ((x > x0) | ((x == x0) & (ii > r0))) if forward else ((x < x0) | ((x == x0) & (ii < r0)))
                m &= ok
                if not m.any():
                    continue
                xm = x[m].min() if forward else x[m].max()
                iim = ii[m & (x == xm)]
                cand = (float(xm), int(iim.min() if forward else iim.max()))
            if cand is None:
                continue
            if best is None or (cand < best if forward else cand > best):
                best = cand
        return best

    def step(self, n: int) -> None:
        panels = self.panels_fn()
        if self.raw < 0 or not panels:
            return
        p = panels[min(self.active, len(panels) - 1)]
        w = self.where(p, self.raw)
        if w is None:
            return
        x0, r0 = w[0], self.raw
        for _ in range(abs(n)):
            nb = self._neighbor(p, x0, r0, n > 0)
            if nb is None:
                break
            x0, r0 = nb
        if r0 != self.raw:
            self.set_pulse(r0, follow=True)

    def jump_end(self, last: bool) -> None:
        panels = self.panels_fn()
        if not panels:
            return
        p = panels[min(self.active, len(panels) - 1)]
        best = None
        for x, _y, ii, _n in p.drawn:
            ok = np.isfinite(x)
            if not ok.any():
                continue
            xe = x[ok].max() if last else x[ok].min()
            iie = ii[ok & (x == xe)]
            cand = (float(xe), int(iie.max() if last else iie.min()))
            if best is None or (cand > best if last else cand < best):
                best = cand
        if best is not None:
            self.set_pulse(best[1], follow=True)

    # ------------------------------------------------------------------ dibujo
    def set_pulse(self, r: int, follow: bool = False) -> None:
        self.raw = int(r)
        self.refresh(follow=follow)
        self.pulseChanged.emit(self.raw)

    def clear(self) -> None:
        self.raw = -1
        self._remove()
        self.pulseChanged.emit(-1)

    def _remove(self) -> None:
        for plot, *items in self.marks.values():
            for it in items:
                plot.removeItem(it)
        self.marks = {}
        self._hide_info()

    def _hide_info(self) -> None:
        if self.info is not None:
            self.info.hide()

    def forget(self) -> None:
        """Las gráficas se han vaciado (``clear()``): olvida pulso y elementos sin tocarlas."""
        self.raw = -1
        self.marks = {}
        self._hide_info()

    def _mark(self, plot):
        """Anillo sobre el pulso + línea vertical; se crean una vez y luego solo se mueven."""
        hit = self.marks.get(id(plot))
        if hit is not None and hit[0] is plot and hit[1] in plot.items:
            return hit[1], hit[2]
        ring = pg.ScatterPlotItem([0], [0], size=17, symbol="o", brush=None, pen=pg.mkPen(CUR_COLOR, width=2.2))
        ring.setZValue(20_000)
        plot.addItem(ring, ignoreBounds=True)
        vline = pg.InfiniteLine(angle=90, movable=False, pen=pg.mkPen(CUR_COLOR, width=1, style=QtCore.Qt.DashLine))
        vline.setZValue(19_999)
        plot.addItem(vline, ignoreBounds=True)
        self.marks[id(plot)] = (plot, ring, vline)
        return ring, vline

    def refresh(self, follow: bool = False) -> None:
        """Vuelve a poner marca y ventanita (tras redibujar las gráficas o cambiar de pulso)."""
        panels = self.panels_fn() if self.raw >= 0 else []
        if not panels:
            self._remove()
            return
        self.active = min(self.active, len(panels) - 1)
        found, used = [], set()
        for pi, p in enumerate(panels):
            w = self.where(p, self.raw)
            found.append(w)
            if w is None:
                continue
            ring, vline = self._mark(p.plot)
            ring.setPos(w[0], w[1])
            vline.setPos(w[0])
            ring.setVisible(True)
            vline.setVisible(True)
            used.add(id(p.plot))
            if follow:
                self._follow(p, w[0], w[1], move_x=(pi == self.active))
        for key, (_plot, *items) in self.marks.items():
            if key not in used:
                for it in items:
                    it.setVisible(False)
        a = self.active if found[self.active] is not None else next(
            (i for i, w in enumerate(found) if w is not None), None)
        if a is None:
            self._hide_info()
            return
        self._show_info(panels, found, a)

    @staticmethod
    def _follow(p: Panel, x: float, y: float, move_x: bool) -> None:
        vb = p.plot.getViewBox()
        (x1, x2), (y1, y2) = vb.viewRange()
        if move_x and not (x1 <= x <= x2):
            w = x2 - x1
            vb.setXRange(x - w / 2, x + w / 2, padding=0)
        if not (y1 <= y <= y2):
            h = y2 - y1
            vb.setYRange(y - h / 2, y + h / 2, padding=0)

    def info_text(self, panels: list[Panel], found: list, a: int) -> str:
        pdw = self.pdw_fn()
        r = self.raw
        p = panels[a]
        name = found[a][2]
        rows: list[tuple[str, str]] = []
        shown: set[str] = set()
        by_label = {v: k for k, v in LABELS.items()}           # ejes de los análisis: «TOA (µs)» → toa
        for q in panels:
            q.x_param = q.x_param or by_label.get(q.x_label)
            q.y_param = q.y_param or by_label.get(q.y_label)

        def val(param, plotted):
            if param in (None, "dtoa", "ttc") or pdw is None or not pdw.has(param):
                return plotted                                  # tal como se dibuja (DTOA local, TTC/10...)
            return float(pdw.get(param)[r])

        rows.append((p.x_label, fmt_value(p.x_param, val(p.x_param, found[a][0]))))
        shown.add(p.x_param)
        for q, w in zip(panels, found):
            if w is None or q.y_param in shown and q.y_param is not None:
                continue
            rows.append((q.y_label, fmt_value(q.y_param, val(q.y_param, w[1]))))
            shown.add(q.y_param)
        extra: list[tuple[str, str]] = []
        if pdw is not None:
            for param in INFO_PARAMS:
                if param in shown or not pdw.has(param):
                    continue
                try:
                    v = float(pdw.get(param)[r])
                except (KeyError, IndexError):
                    continue
                extra.append((LABELS.get(param, param), fmt_value(param, v)))
        head = f"Pulso nº {r + 1:,}".replace(",", ".")
        if name:
            head += f"  ·  {name}"
        wl = max(len(k) for k, _ in rows + extra)
        wv = max(len(v) for _, v in rows + extra)
        lines = [head, ""] + [f"{k:<{wl}}  {v:>{wv}}" for k, v in rows]
        if extra:
            lines.append("─" * (wl + wv + 2))
            lines += [f"{k:<{wl}}  {v:>{wv}}" for k, v in extra]
        lines += ["", "← → pulso a pulso · Esc cerrar"]
        return "\n".join(lines)

    def _show_info(self, panels, found, a) -> None:
        """Ventanita flotante sobre la vista (no se recorta en el borde de la gráfica)."""
        p = panels[a]
        x, y = found[a][0], found[a][1]
        vb = p.plot.getViewBox()
        views = vb.scene().views() if vb.scene() is not None else []
        if not views:
            return
        view = views[0]
        lab = self.info
        if lab is None or lab.parent() is not view:
            if lab is not None:
                lab.deleteLater()
            lab = self.info = QtWidgets.QLabel(view)
            lab.setTextFormat(QtCore.Qt.PlainText)                # texto plano: maquetar HTML es 30× más lento
            f = QtGui.QFont("Consolas")
            f.setStyleHint(QtGui.QFont.Monospace)
            f.setPointSizeF(8.5)
            lab.setFont(f)
            lab.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
            lab.setStyleSheet(f"QLabel {{ background: rgba(18, 20, 32, 232); color: #fff; border: 1px solid {CUR_COLOR};"
                              " border-radius: 4px; padding: 4px 7px; }")
        lab.setText(self.info_text(panels, found, a))
        lab.adjustSize()
        pt = view.mapFromScene(vb.mapViewToScene(QtCore.QPointF(x, y)))
        W, H, w, h, g = view.width(), view.height(), lab.width(), lab.height(), 16
        px = pt.x() + g if pt.x() + g + w <= W or pt.x() - g - w < 0 else pt.x() - g - w
        py = pt.y() + g if pt.y() + g + h <= H or pt.y() - g - h < 0 else pt.y() - g - h
        lab.move(int(max(0, min(px, W - w))), int(max(0, min(py, H - h))))
        lab.show()
        lab.raise_()
