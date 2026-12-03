"""Herramientas y ECM: análisis grupal (appgrp), RGPO (appecm) y cover pulse (appcoverpulse)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.analysis import ecm as E
from pulpro.analysis import groups as G
from pulpro.analysis.results import DIST_NAMES, res_dat
from pulpro.gui.analysis_base import GRAY, AnalysisDialog, SelectablePlot
from pulpro.gui.widgets import busy, error_box, plain_axes, qcolor

Qt = QtCore.Qt
RED, BLUE, ORANGE, CYAN, GREEN = "#ff4040", "#4a90ff", "#ff9f1c", "#2ec4d6", "#3cb44b"


def hist_plot(title: str, xlabel: str) -> pg.PlotWidget:
    p = pg.PlotWidget(title=title)
    p.showGrid(x=True, y=True, alpha=0.25)
    plain_axes(p.getPlotItem())
    p.setLabel("bottom", xlabel)
    p.setLabel("left", "realizaciones")
    return p


def draw_hist(pw: pg.PlotWidget, data: np.ndarray, bins, color=BLUE, clear=True, name=None, sign=1):
    if clear:
        pw.clear()
    data = np.asarray(data, dtype=float)
    if data.size == 0:
        return
    h, e = np.histogram(data, bins=bins)
    pw.addItem(pg.BarGraphItem(x0=e[:-1], x1=e[1:], height=sign * h, brush=qcolor(color, 0.8), pen=None, name=name))


def spin(lo, hi, val, dec=3, step=1.0, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    s.setSingleStep(step)
    if suffix:
        s.setSuffix(suffix)
    return s


# ============================================================= ANÁLISIS GRUPAL
class GroupsDialog(AnalysisDialog):
    TITLE = "Análisis grupal de descriptores"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.groups = None
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Ventana de grupo:"))
        self.win = spin(0.001, 1e7, 1.0, 3, 0.5, " µs")
        self.win.setToolTip("Los pulsos cuyo TOA, medido desde el primero del grupo, cabe en la ventana forman un grupo "
                            "(grp_det.m)")
        h.addWidget(self.win)
        b = QtWidgets.QPushButton("Detección")
        b.clicked.connect(self.run)
        h.addWidget(b)
        h.addStretch(1)
        self.root.addLayout(h)
        self.tabs = QtWidgets.QTabWidget()
        self.toa_plot = self.register_plot(SelectablePlot("TOA (µs)", "DTOA (µs)"))
        self.tabs.addTab(self.toa_plot, "Pulsos")
        self.cod = pg.PlotWidget(title="Codificación de grupos")
        self.cod.showGrid(x=True, y=True, alpha=0.25)
        self.cod.setLabel("bottom", "nº de grupo")
        self.cod.setLabel("left", "TOA en el grupo (µs)")
        self.tabs.addTab(self.cod, "Codificación")
        self.h_toa0 = hist_plot("Histograma de TOA de los pulsos del grupo (referidos al primero)", "TOA(0) (µs)")
        self.tabs.addTab(self.h_toa0, "Histograma TOA(0)")
        self.h_np = hist_plot("Pulsos por grupo", "nº de pulsos")
        self.tabs.addTab(self.h_np, "Pulsos por grupo")
        self.root.addWidget(self.tabs, 1)
        out = QtWidgets.QHBoxLayout()
        self.res_lbl = QtWidgets.QLabel("")
        self.res_lbl.setWordWrap(True)
        out.addWidget(self.res_lbl, 1)
        self.ext = QtWidgets.QComboBox()
        self.ext.addItems(["Extracción parcial (deja el primer pulso de cada grupo)",
                           "Extracción total (quita los grupos enteros)"])
        out.addWidget(self.ext)
        for txt, fn in (("Seleccionar pulsos de grupo", self._select), ("Capa con los grupos", self._layer_groups),
                        ("Capa tras la extracción", self._layer_extract), ("Guardar resultado", self._store)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            out.addWidget(b)
        self.root.addLayout(out)

    @busy
    def run(self):
        idx = self.require(3)
        if idx is None:
            return
        toa = self.v("toa", idx)
        g = G.grp_det(toa, self.win.value())
        self.groups = g
        prj = self.main.prj
        self.toa_plot.clear()
        dt = lambda i: np.asarray(prj.pdw.values("dtoa", i, local_dtoa=False))
        self.toa_plot.add_layer_points(prj, idx, lambda i: self.v("toa", i), dt)
        if len(g):
            gi = idx[g.pulses()]
            self.toa_plot.pw.addItem(pg.ScatterPlotItem(self.v("toa", gi), dt(gi), pen=pg.mkPen(RED, width=1.2),
                                                        brush=None, size=9))
        self.toa_plot.pw.setTitle(f"Pulsos: {idx.size}   Grupos detectados: {len(g)}", color="#9fc5ff")
        self.toa_plot.show_selection(self.main.selection)
        self.cod.clear()
        self.h_toa0.clear()
        self.h_np.clear()
        if len(g) == 0:
            self.res_lbl.setText("No se han detectado grupos con esta ventana.")
            return
        _, mat = G.grp_cod(toa, g)
        rows = np.arange(1, mat.shape[0] + 1)
        for c in range(mat.shape[1]):
            col = pg.intColor(c, hues=max(mat.shape[1], 3))
            self.cod.plot(rows, mat[:, c], pen=None, symbol="o", symbolSize=4, symbolBrush=col, symbolPen=None,
                          connect="finite")
        t0 = G.grp_toa(toa, g)
        draw_hist(self.h_toa0, t0, 50)
        draw_hist(self.h_np, g.count, np.arange(0, g.count.max() + 2) - 0.5)
        ppg = res_dat(g.count.astype(float), 1, 10)
        pgri = res_dat(t0[t0 != 0], 1, 10)
        txt = [f"{len(g)} grupos con {g.count.sum()} pulsos ({100 * g.count.sum() / idx.size:.1f} %)."]
        if ppg.ok:
            txt.append("Pulsos por grupo (PPG): " + ", ".join(f"{a:.0f} ({b:.0f} %)" for a, b in ppg.levels))
        if pgri.ok:
            txt.append("Retardos en el grupo (PGRI): " + ", ".join(f"{a:.3f} µs ({b:.0f} %)" for a, b in pgri.levels))
        self.res_lbl.setText("   ".join(txt))
        self._summary = {"ventana_us": self.win.value(), "grupos": len(g), "pulsos_en_grupos": int(g.count.sum()),
                         "PPG": ppg.levels.round(3).tolist() if ppg.ok else [],
                         "PGRI": pgri.levels.round(4).tolist() if pgri.ok else []}

    def _group_idx(self):
        if self.groups is None or len(self.groups) == 0:
            error_box(self, self.TITLE, "Haga primero la detección")
            return None
        return self.src_idx[self.groups.pulses()]

    def _select(self):
        gi = self._group_idx()
        if gi is not None:
            self.main.set_selection(gi)

    def _layer_groups(self):
        gi = self._group_idx()
        if gi is not None:
            self.make_layer(f"Grupos_{self.win.value():g}us", gi, f"pulsos en grupos, ventana {self.win.value()} µs")

    def _layer_extract(self):
        if self._group_idx() is None:
            return
        modo = 1 if self.ext.currentIndex() == 0 else 0
        sup = G.grp_sup(self.groups, self.src_idx.size, modo)
        keep = np.setdiff1d(np.arange(self.src_idx.size), sup)
        name = "Sin_grupos_parcial" if modo == 1 else "Sin_grupos_total"
        self.make_layer(name, self.src_idx[keep], self.ext.currentText())

    def _store(self):
        if getattr(self, "_summary", None):
            self.store("Análisis grupal", self._summary)


# ======================================================================= RGPO
class RgpoDialog(AnalysisDialog):
    TITLE = "Análisis RGPO"
    Y_OPTS = [("DTOA ECM (retardo en el grupo)", "ecm"), ("DTOA+PW ECM", "ecm_pw"), ("DTOA", "dtoa"),
              ("PA", "pa"), ("PW", "pw"), ("PF", "pf")]

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.data = None
        self.fit = None
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Ventana de detección:"))
        self.win = spin(0.1, 1e6, 30.0, 1, 0.1, " µs")
        h.addWidget(self.win)
        b = QtWidgets.QPushButton("Detectar")
        b.clicked.connect(self.run)
        h.addWidget(b)
        h.addWidget(QtWidgets.QLabel("  X:"))
        self.xsel = QtWidgets.QComboBox()
        self.xsel.addItems(["TOA", "Nº pulso"])
        self.xsel.currentIndexChanged.connect(self.draw)
        h.addWidget(self.xsel)
        h.addWidget(QtWidgets.QLabel("Y:"))
        self.ysel = QtWidgets.QComboBox()
        for lab, key in self.Y_OPTS:
            self.ysel.addItem(lab, key)
        self.ysel.currentIndexChanged.connect(self.draw)
        h.addWidget(self.ysel)
        self.frame_mode = QtWidgets.QCheckBox("El rectángulo marca el marco de estima")
        self.frame_mode.setChecked(True)
        self.frame_mode.setToolTip("Marcado: el rectángulo dibujado define el marco donde se ajusta la parábola.\n"
                                   "Desmarcado: el rectángulo pasa los pulsos a la selección del editor.")
        h.addWidget(self.frame_mode)
        h.addStretch(1)
        self.root.addLayout(h)
        self.tabs = QtWidgets.QTabWidget()
        self.plot = SelectablePlot("TOA (µs)", "DTOA ECM (µs)")
        self.plots.append(self.plot)
        self.plot.vb.sigRegion.connect(self._frame)
        self.plot.regionSelected.connect(self._sel_region)
        self.tabs.addTab(self.plot, "RGPO")
        gw = QtWidgets.QWidget()
        gl = QtWidgets.QGridLayout(gw)
        self.g_cod = pg.PlotWidget(title="Codificación de grupos")
        self.g_toa = hist_plot("Histograma de los TOA del grupo de ECM", "TOA(0) (µs)")
        self.g_np = hist_plot("Pulsos por grupo de ECM", "nº de pulsos")
        gl.addWidget(self.g_cod, 0, 0, 1, 2)
        gl.addWidget(self.g_toa, 1, 0)
        gl.addWidget(self.g_np, 1, 1)
        self.tabs.addTab(gw, "Gráficas")
        self.g_lt = hist_plot("Tiempos de look-through (DTOA de los pulsos fuera de grupo)", "µs")
        self.tabs.addTab(self.g_lt, "Look-through")
        self.root.addWidget(self.tabs, 1)
        res = QtWidgets.QGridLayout()
        self.lbl = {}
        for c, (k, lab) in enumerate((("acel", "Aceleración (m/s²)"), ("vel", "Velocidad (m/s)"),
                                      ("dist", "Distancia (km)"), ("n", "Pulsos en el marco"))):
            res.addWidget(QtWidgets.QLabel(lab), 0, c)
            self.lbl[k] = QtWidgets.QLabel("—")
            self.lbl[k].setStyleSheet("font-weight:bold; color:#9fc5ff")
            res.addWidget(self.lbl[k], 1, c)
        res.addWidget(QtWidgets.QLabel("Curva teórica: a"), 0, 4)
        self.a_in = spin(-1e9, 1e9, 0.0, 4, 1)
        res.addWidget(self.a_in, 1, 4)
        res.addWidget(QtWidgets.QLabel("v"), 0, 5)
        self.v_in = spin(-1e9, 1e9, 0.0, 2, 1)
        res.addWidget(self.v_in, 1, 5)
        b = QtWidgets.QPushButton("Calcular curva")
        b.setToolTip("Dibuja la curva para la aceleración y velocidad indicadas dentro del marco (gen_par_rgpo.m)")
        b.clicked.connect(self._calc)
        res.addWidget(b, 1, 6)
        for c, (txt, fn) in enumerate((("Capa ECM (pulsos en grupos)", self._layer_ecm),
                                       ("Capa look-through", self._layer_lt), ("Guardar resultado", self._store))):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            res.addWidget(b, c % 2, 7 + c // 2)
        self.root.addLayout(res)
        self._frame_box = None

    @busy
    def run(self):
        idx = self.require(3)
        if idx is None:
            return
        self.data = E.rgpo_detect(self.v("toa", idx), self.win.value())
        self.fit = None
        for k in self.lbl:
            self.lbl[k].setText("—")
        d = self.data
        toa = self.v("toa", idx)
        self.g_cod.clear()
        if len(d.groups):
            _, mat = G.grp_cod(toa, d.groups)
            rows = np.arange(1, mat.shape[0] + 1)
            for c in range(mat.shape[1]):
                self.g_cod.plot(rows, mat[:, c], pen=None, symbol="o", symbolSize=4,
                                symbolBrush=pg.intColor(c, hues=max(mat.shape[1], 3)), symbolPen=None)
            draw_hist(self.g_toa, G.grp_toa(toa, d.groups), 50)
            draw_hist(self.g_np, d.groups.count, np.arange(0, d.groups.count.max() + 6) - 0.5)
        if d.look_through.size > 1:
            draw_hist(self.g_lt, np.diff(toa[d.look_through]), 50, ORANGE)
        self.set_info(f"{len(d.groups)} grupos · {d.pulses.size} pulsos ECM · {d.look_through.size} look-through")
        self.draw()

    def _xy(self):
        d, idx = self.data, self.src_idx
        key = self.ysel.currentData()
        if self.xsel.currentIndex() == 0:
            x, xl = d.toa_ecm if key in ("ecm", "ecm_pw") else self.v("toa", idx[d.pulses]), "TOA (µs)"
            xlt = self.v("toa", idx[d.look_through])
        else:
            x, xl = d.pulses.astype(float) + 1, "Nº pulso"
            xlt = d.look_through.astype(float) + 1
        if key == "ecm":
            y = d.dtoa_ecm
        elif key == "ecm_pw":
            y = d.dtoa_ecm + (self.v("pw", idx[d.pulses]) if self.main.prj.pdw.has("pw") else 0)
        elif key == "dtoa":
            t = self.v("toa", idx[d.pulses])
            y = np.concatenate(([t[1] - t[0]], np.diff(t))) if t.size > 1 else np.zeros(t.size)
        else:
            if not self.main.prj.pdw.has(key):
                return None
            y = self.v(key, idx[d.pulses])
        ylt = (np.zeros(xlt.size) if key in ("ecm", "ecm_pw", "dtoa")
               else self.v(key, idx[d.look_through]))
        return x, y, xl, xlt, ylt

    def draw(self):
        if self.data is None or self.data.pulses.size == 0:
            return
        r = self._xy()
        if r is None:
            error_box(self, self.TITLE, "La captura no tiene ese descriptor")
            return
        x, y, xl, xlt, ylt = r
        self.plot.clear()
        self._frame_box = None
        self.plot.pw.setLabel("bottom", xl)
        self.plot.pw.setLabel("left", self.ysel.currentText() + " (µs)" if self.ysel.currentData() in
                              ("ecm", "ecm_pw", "dtoa") else self.ysel.currentText())
        raw = self.src_idx[self.data.pulses]
        if self.ysel.currentData() == "ecm_pw" and self.main.prj.pdw.has("pw"):
            seg_x = np.repeat(x, 2)
            seg_y = np.column_stack([self.data.dtoa_ecm, y]).ravel()
            self.plot.pw.addItem(pg.PlotCurveItem(seg_x, seg_y, pen=pg.mkPen("#d050d0"), connect="pairs"))
        self.plot.add_points(x, y, raw, BLUE, 5, "o", "ECM")
        if xlt.size:
            self.plot.add_points(xlt, ylt, self.src_idx[self.data.look_through], "#e0e0e0", 6, "star", "look-through")
        if self.fit is not None and self.xsel.currentIndex() == 0 and self.ysel.currentData() in ("ecm", "ecm_pw"):
            self.plot.pw.plot(self.fit.x, self.fit.y, pen=pg.mkPen(RED, width=2))
        self.plot.show_selection(self.main.selection)
        self.plot.vb.autoRange()

    def _frame(self, poly, mods):
        if not self.frame_mode.isChecked() or self.data is None:
            return
        if self.xsel.currentIndex() != 0 or self.ysel.currentData() not in ("ecm", "ecm_pw"):
            error_box(self, self.TITLE, "El ajuste se hace con X = TOA e Y = DTOA ECM o DTOA+PW ECM")
            return
        x1, y1 = poly.min(axis=0)
        x2, y2 = poly.max(axis=0)
        self._frame_xy = (x1, y1, x2, y2)
        x, y, *_ = self._xy()
        self.fit = E.est_par_rgpo(x, y, x1, y1, x2, y2)
        if self._frame_box is not None:
            self.plot.pw.removeItem(self._frame_box)
        self._frame_box = pg.PlotCurveItem([x1, x2, x2, x1, x1], [y1, y1, y2, y2, y1],
                                           pen=pg.mkPen(GREEN, style=Qt.DashLine))
        self.plot.pw.addItem(self._frame_box)
        if self.fit is None:
            for k in self.lbl:
                self.lbl[k].setText("—")
            self.lbl["n"].setText("< 3")
            return
        f = self.fit
        self.lbl["acel"].setText(f"{f.aceleracion:.6f}")
        self.lbl["vel"].setText(f"{f.velocidad:.2f}")
        self.lbl["dist"].setText(f"{f.distancia:.2f}")
        self.lbl["n"].setText(str(f.n))
        self.plot.pw.plot(f.x, f.y, pen=pg.mkPen(RED, width=2))

    def _sel_region(self, idx, mods):
        if not self.frame_mode.isChecked():
            self.main.on_region(idx, mods)

    def _calc(self):
        if self.data is None or not hasattr(self, "_frame_xy"):
            error_box(self, self.TITLE, "Marque antes el marco con un rectángulo")
            return
        x, y, *_ = self._xy()
        sx, sy = E.gen_par_rgpo(self.a_in.value(), self.v_in.value(), x, y, *self._frame_xy)
        if sx.size:
            self.plot.pw.plot(sx, sy, pen=pg.mkPen(GREEN, width=2, style=Qt.DashLine))

    def _layer_ecm(self):
        if self.data is not None:
            self.make_layer("RGPO_ECM", self.src_idx[self.data.pulses], f"grupos RGPO, ventana {self.win.value()} µs")

    def _layer_lt(self):
        if self.data is not None:
            self.make_layer("RGPO_look_through", self.src_idx[self.data.look_through], "pulsos fuera de grupo")

    def _store(self):
        if self.data is None:
            return
        s = {"ventana_us": self.win.value(), "grupos": len(self.data.groups),
             "pulsos_ecm": int(self.data.pulses.size), "look_through": int(self.data.look_through.size)}
        if self.fit is not None:
            s.update(aceleracion_m_s2=round(self.fit.aceleracion, 6), velocidad_m_s=round(self.fit.velocidad, 2),
                     distancia_km=round(self.fit.distancia, 3), pulsos_marco=self.fit.n)
        self.store("RGPO", s)


# ================================================================ COVER PULSE
class CoverPulseDialog(AnalysisDialog):
    TITLE = "Análisis de cover pulse"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        g = QtWidgets.QGridLayout()
        g.addWidget(QtWidgets.QLabel("Umbral PW:"), 0, 0)
        self.upw = spin(0, 1e6, 0.0, 4, 0.1, " µs")
        self.upw.setSpecialValueText("media")
        self.upw.setToolTip("pw > umbral = pulso de cubierta; pw ≤ umbral = amenaza. 0 = media de PW")
        g.addWidget(self.upw, 0, 1)
        g.addWidget(QtWidgets.QLabel("PRI:"), 0, 2)
        self.pri = spin(0.0001, 1e9, 1000.0, 4, 0.1, " µs")
        g.addWidget(self.pri, 0, 3)
        self.op = QtWidgets.QComboBox()
        self.op.addItems(["×", "÷"])
        g.addWidget(self.op, 0, 4)
        self.factor = QtWidgets.QSpinBox()
        self.factor.setRange(1, 24)
        g.addWidget(self.factor, 0, 5)
        g.addWidget(QtWidgets.QLabel("Ajuste fino:"), 0, 6)
        self.fine = QtWidgets.QSlider(Qt.Horizontal)
        self.fine.setRange(-1000, 1000)
        self.fine.setToolTip("±1 % del PRI")
        g.addWidget(self.fine, 0, 7)
        g.addWidget(QtWidgets.QLabel("Fase:"), 1, 0)
        self.fase = QtWidgets.QSlider(Qt.Horizontal)
        self.fase.setRange(0, 1000)
        g.addWidget(self.fase, 1, 1, 1, 3)
        g.addWidget(QtWidgets.QLabel("Raster X:"), 1, 4)
        self.rx = QtWidgets.QComboBox()
        self.rx.addItems(["Nº pulso", "TOA"])
        g.addWidget(self.rx, 1, 5)
        g.addWidget(QtWidgets.QLabel("Y:"), 1, 6)
        self.ry = QtWidgets.QComboBox()
        self.ry.addItems(["Comienzo de pulso", "Mitad de pulso", "TOA + PW (segmento)"])
        g.addWidget(self.ry, 1, 7)
        b = QtWidgets.QPushButton("Cargar datos")
        b.clicked.connect(self.load)
        g.addWidget(b, 0, 8)
        self.pri_lbl = QtWidgets.QLabel("")
        g.addWidget(self.pri_lbl, 1, 8)
        self.root.addLayout(g)
        for w in (self.upw, self.pri):
            w.valueChanged.connect(self.draw)
        for w in (self.op, self.rx, self.ry):
            w.currentIndexChanged.connect(self.draw)
        for w in (self.factor, self.fine, self.fase):
            w.valueChanged.connect(self.draw)
        self.tabs = QtWidgets.QTabWidget()
        self.raster = self.register_plot(SelectablePlot("Nº pulso", "Raster TOA (µs)"))
        self.tabs.addTab(self.raster, "Raster")
        self.evo = pg.PlotWidget()
        self.evo.showGrid(x=True, y=True, alpha=0.25)
        self.evo.setLabel("left", "pulsos por secuencia: cubierta (+) / amenaza (−)")
        self.tabs.addTab(self.evo, "Evolución de secuencias")
        self.hseq = hist_plot("Histograma del nº de pulsos consecutivos: cubierta (+) / amenaza (−)", "nº de pulsos")
        self.tabs.addTab(self.hseq, "Histograma de secuencias")
        self.hsync = hist_plot("Comienzos y finales de pulso sincronizados con el PRI", "relación de cubierta (µs)")
        self.tabs.addTab(self.hsync, "Sincronización")
        hw = QtWidgets.QWidget()
        hl = QtWidgets.QHBoxLayout(hw)
        self.h_dtoa = hist_plot("DTOA", "µs")
        self.h_pw = hist_plot("PW: cubierta / amenaza", "µs")
        hl.addWidget(self.h_dtoa)
        hl.addWidget(self.h_pw)
        self.tabs.addTab(hw, "Histogramas")
        self.tabs.currentChanged.connect(lambda *_: self.draw())
        self.root.addWidget(self.tabs, 1)
        out = QtWidgets.QHBoxLayout()
        self.res_lbl = QtWidgets.QLabel("")
        out.addWidget(self.res_lbl, 1)
        for txt, fn in (("Capas cubierta / amenaza", self._layers), ("Guardar resultado", self._store)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            out.addWidget(b)
        self.root.addLayout(out)
        self.toa = self.pw = None

    def load(self):
        idx = self.require(3, ("toa", "pw"))
        if idx is None:
            return
        self.toa, self.pw = self.v("toa", idx), self.v("pw", idx)
        for w, v in ((self.pri, float(np.mean(np.diff(self.toa)))), (self.upw, 0.0)):
            w.blockSignals(True)
            w.setValue(v)
            w.blockSignals(False)
        self.draw()

    def cur_pri(self) -> float:
        f = self.factor.value() if self.op.currentIndex() == 0 else 1 / self.factor.value()
        return self.pri.value() * f * (1 + self.fine.value() / 1000 * 0.01)

    def cur_upw(self) -> float:
        return self.upw.value() or float(np.mean(self.pw))

    def draw(self):
        if self.toa is None:
            return
        pri, upw = self.cur_pri(), self.cur_upw()
        fase = self.fase.value() / 1000 * pri
        self.pri_lbl.setText(f"PRI efectivo {pri:.4f} µs · umbral {upw:.4g} µs")
        cover = self.pw > upw
        idx = self.src_idx
        tab = self.tabs.currentIndex()
        if tab == 0:
            self.raster.clear()
            ref = self.ry.currentIndex() + 1
            xs = np.arange(1, self.toa.size + 1, dtype=float) if self.rx.currentIndex() == 0 else self.toa
            self.raster.pw.setLabel("bottom", self.rx.currentText())
            if ref == 3:
                for m, col in ((cover, ORANGE), (~cover, CYAN)):
                    y0 = E.cvp_raster(self.toa[m], self.pw[m], pri, fase, 1)
                    y1 = y0 + self.pw[m]
                    self.raster.pw.addItem(pg.PlotCurveItem(np.repeat(xs[m], 2), np.column_stack([y0, y1]).ravel(),
                                                            pen=pg.mkPen(col), connect="pairs"))
                ref = 1
            for m, col, name in ((cover, ORANGE, "cubierta"), (~cover, CYAN, "amenaza")):
                self.raster.add_points(xs[m], E.cvp_raster(self.toa[m], self.pw[m], pri, fase, ref), idx[m], col, 4,
                                       "o", name)
            self.raster.pw.setTitle(f"Raster con PRI = {pri:.4f} µs · cubierta (naranja) / amenaza (cian)",
                                    color="#9fc5ff")
            self.raster.show_selection(self.main.selection)
        elif tab in (1, 2):
            seq = E.cvp_evolucion(self.pw, upw)
            if tab == 1:
                self.evo.clear()
                for st, num, col, sgn in ((seq.start_cover, seq.num_cover, ORANGE, 1),
                                          (seq.start_threat, seq.num_threat, CYAN, -1)):
                    xs = st.astype(float) + 1
                    self.evo.addItem(pg.PlotCurveItem(np.repeat(xs, 2), np.column_stack([np.zeros(xs.size), sgn * num]).ravel(),
                                                      pen=pg.mkPen(col), connect="pairs"))
                self.evo.setLabel("bottom", "nº pulso")
            else:
                mx = max(seq.num_cover.max(initial=0), seq.num_threat.max(initial=0))
                bins = np.arange(0, mx + 2) - 0.5
                draw_hist(self.hseq, seq.num_cover, bins, ORANGE, True, "cubierta")
                draw_hist(self.hseq, seq.num_threat, bins, CYAN, False, "amenaza", sign=-1)
            self.res_lbl.setText(f"Secuencias de cubierta: {seq.num_cover.size} (media {seq.num_cover.mean() if seq.num_cover.size else 0:.1f} pulsos) · "
                                 f"amenaza: {seq.num_threat.size} (media {seq.num_threat.mean() if seq.num_threat.size else 0:.1f})")
        elif tab == 3:
            a, c = E.cvp_pulsos(self.toa, self.pw, pri, upw)
            bins = np.arange(-100, 100.5, 0.5)
            draw_hist(self.hsync, a, bins, CYAN, True, "amenaza")
            draw_hist(self.hsync, c, bins, ORANGE, False, "cubierta")
        elif tab == 4:
            draw_hist(self.h_dtoa, np.diff(self.toa), 100)
            allpw = self.pw
            bins = np.linspace(allpw.min(), allpw.max() + 1e-9, 80)
            draw_hist(self.h_pw, allpw[cover], bins, ORANGE, True, "cubierta")
            draw_hist(self.h_pw, allpw[~cover], bins, CYAN, False, "amenaza")

    def _layers(self):
        if self.toa is None:
            return
        cover = self.pw > self.cur_upw()
        if cover.any():
            self.make_layer("Cover_pulse", self.src_idx[cover], f"pw > {self.cur_upw():.4g} µs")
        if (~cover).any():
            self.make_layer("Amenaza", self.src_idx[~cover], f"pw ≤ {self.cur_upw():.4g} µs")

    def _store(self):
        if self.toa is None:
            return
        seq = E.cvp_evolucion(self.pw, self.cur_upw())
        self.store("Cover pulse", {"umbral_pw_us": round(self.cur_upw(), 4), "pri_us": round(self.cur_pri(), 4),
                                   "pulsos_cubierta": int((self.pw > self.cur_upw()).sum()),
                                   "secuencias_cubierta": int(seq.num_cover.size),
                                   "secuencias_amenaza": int(seq.num_threat.size)})
