"""Análisis sobre la señal bruta: intrapulso (appintra) y forma de pulso / pendientes (appendnt)."""
from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.analysis import intra as IN
from pulpro.analysis import slopes as SL
from pulpro.gui.analysis_base import AnalysisDialog
from pulpro.gui.ecm_dialogs import BLUE, CYAN, ORANGE, RED, spin
from pulpro.gui.widgets import busy, error_box, plain_axes, qcolor

Qt = QtCore.Qt


def small_plot(title, xl="", yl=""):
    p = pg.PlotWidget(title=title)
    p.showGrid(x=True, y=True, alpha=0.25)
    plain_axes(p.getPlotItem())
    p.setLabel("bottom", xl)
    p.setLabel("left", yl)
    return p


class SignalDialog(AnalysisDialog):
    """Base: asegura que hay fichero de señal y muestra su descripción."""

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        h = QtWidgets.QHBoxLayout()
        self.sig_lbl = QtWidgets.QLabel("")
        self.sig_lbl.setWordWrap(True)
        h.addWidget(self.sig_lbl, 1)
        b = QtWidgets.QPushButton("Cambiar fichero de señal…")
        b.clicked.connect(lambda: self._signal(force_dialog=True))
        h.addWidget(b)
        self.root.addLayout(h)

    def _signal(self, force_dialog=False):
        sig = self.main.signal_file(force_dialog=force_dialog)
        self.sig_lbl.setText(("Señal: " + sig.describe()) if sig else "Sin fichero de señal")
        return sig

    def refresh_sources(self, keep=False, default=None):
        super().refresh_sources(keep, default)
        sig = self.main.signal_file(ask=False)
        self.sig_lbl.setText(("Señal: " + sig.describe()) if sig else
                             "Sin fichero de señal: se pedirá al analizar (.AMA/.FMA/.I/.Q, .afm, .lam, .tam)")

    def pulses(self, n_min=1):
        idx = self.require(n_min, ("toa", "pw"))
        if idx is None:
            return None, None
        sig = self._signal()
        if sig is None:
            return None, None
        return idx, sig


# =================================================================== INTRAPULSO
class IntraDialog(SignalDialog):
    TITLE = "Análisis intrapulso"
    COLS = ["Pulso", "TOA (µs)", "PW (µs)", "TTC", "F mín (MHz)", "F media", "F máx", "Corr. Barker"]

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.results: dict[int, IN.IntraResult] = {}
        self.order: list[int] = []
        self._next = 0
        g = QtWidgets.QHBoxLayout()
        g.addWidget(QtWidgets.QLabel("Primer pulso:"))
        self.first = QtWidgets.QSpinBox()
        self.first.setRange(1, 10_000_000)
        g.addWidget(self.first)
        g.addWidget(QtWidgets.QLabel("Nº pulsos:"))
        self.npul = QtWidgets.QSpinBox()
        self.npul.setRange(1, 10_000_000)
        self.npul.setValue(3)
        g.addWidget(self.npul)
        g.addWidget(QtWidgets.QLabel("Filtro de frecuencia:"))
        self.lfilt = spin(0.004, 10, 0.5, 3, 0.1, " µs")
        g.addWidget(self.lfilt)
        g.addWidget(QtWidgets.QLabel("Umbral frec.:"))
        self.ufrec = spin(0, 100, 2.0, 2, 0.5, " MHz")
        self.ufrec.setToolTip("Variación mínima de frecuencia entre tramos para decidir FM (det_modf.m)")
        g.addWidget(self.ufrec)
        g.addWidget(QtWidgets.QLabel("Umbral fase:"))
        self.ufase = spin(0, 100, 0.0, 2, 0.5, " MHz")
        g.addWidget(self.ufase)
        self.lms = QtWidgets.QCheckBox("Filtrar pulso (LMS)")
        g.addWidget(self.lms)
        self.demod = QtWidgets.QCheckBox("Demodular a 50 MHz")
        self.demod.setToolTip("Quita la frecuencia media y diezma a ~50 MHz de muestreo (cond_pulso.m)")
        g.addWidget(self.demod)
        g.addWidget(QtWidgets.QLabel("F. captación:"))
        self.fcap = spin(-1e6, 1e6, 0.0, 3, 1, " MHz")
        self.fcap.setToolTip("Se suma a las frecuencias medidas (get_fcaptacion)")
        g.addWidget(self.fcap)
        self.root.addLayout(g)
        b = QtWidgets.QHBoxLayout()
        for txt, fn in (("Analizar", self.analyze), ("Pulso a pulso (siguiente)", self.step),
                        ("Todos los pulsos", self.analyze_all)):
            w = QtWidgets.QPushButton(txt)
            w.clicked.connect(fn)
            b.addWidget(w)
        b.addStretch(1)
        self.cur_lbl = QtWidgets.QLabel("")
        self.cur_lbl.setStyleSheet("font-weight:bold; color:#9fc5ff")
        b.addWidget(self.cur_lbl)
        self.root.addLayout(b)
        split = QtWidgets.QSplitter(Qt.Vertical)
        self.tabs = QtWidgets.QTabWidget()
        gw = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(gw)
        self.p_iq = small_plot("Señales (I, Q)", "t (µs)", "V")
        self.p_fft = small_plot("FFT y FFT²", "MHz", "nivel")
        self.p_f = small_plot("Frecuencia sin filtrar y filtrada", "t (µs)", "MHz")
        self.p_const = small_plot("I + jQ", "I", "Q")
        self.p_const.setAspectLocked(True)
        self.p_fase = small_plot("Fase", "t (µs)", "grados")
        self.p_xc = small_plot("Correlación intrapulso", "t (µs)", "xcorr")
        for k, p in enumerate((self.p_iq, self.p_fft, self.p_f, self.p_const, self.p_fase, self.p_xc)):
            grid.addWidget(p, k // 2, k % 2)
        self.tabs.addTab(gw, "Pulso")
        sw = QtWidgets.QWidget()
        sl = QtWidgets.QHBoxLayout(sw)
        self.p_sum_ttc = small_plot("Tipo de modulación por pulso", "TOA (µs)", "código TTC")
        self.p_sum_f = small_plot("Frecuencias por pulso", "TOA (µs)", "MHz")
        sl.addWidget(self.p_sum_ttc)
        sl.addWidget(self.p_sum_f)
        self.tabs.addTab(sw, "Resumen")
        split.addWidget(self.tabs)
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.itemSelectionChanged.connect(self._row_selected)
        split.addWidget(self.table)
        split.setSizes([560, 200])
        self.root.addWidget(split, 1)
        out = QtWidgets.QHBoxLayout()
        self.sum_lbl = QtWidgets.QLabel("")
        out.addWidget(self.sum_lbl, 1)
        for txt, fn in (("Capas por tipo de modulación", self._layers), ("Seleccionar analizados", self._select),
                        ("Guardar resultado", self._store)):
            w = QtWidgets.QPushButton(txt)
            w.clicked.connect(fn)
            out.addWidget(w)
        self.root.addLayout(out)

    # -------------------------------------------------------------- análisis
    def _one(self, sig, raw: int) -> IN.IntraResult | None:
        pdw = self.main.prj.pdw
        toa = float(pdw.get("toa")[raw])
        pw = float(pdw.get("pw")[raw])
        pf = float(pdw.get("pf")[raw]) if pdw.has("pf") else 0.0
        try:
            s, Fm, _ = sig.iq(toa, pw, pf, self.fcap.value())
        except Exception as e:  # noqa: BLE001
            self.main.log(f"Intrapulso: pulso {raw + 1} no leído ({e})")
            return None
        if s.size < 4:
            return None
        fps = 0.0
        Fp = Fm
        if self.demod.isChecked():
            R = int(np.floor(Fm / 50))
            if R >= 1:
                Fp = Fm / R
                s, fps = IN.cond_pulso(s, R)
                fps *= Fm
        r = IN.ana_intra(s, Fp, self.lfilt.value(), self.lms.isChecked(), 0.05, self.ufrec.value(),
                         self.ufase.value())
        off = fps + self.fcap.value()
        r.f_med, r.f_max, r.f_min = r.f_med + off, r.f_max + off, r.f_min + off
        r.F, r.Ff = r.F + fps, r.Ff + fps
        return r

    def _run(self, positions: list[int]):
        idx, sig = self.pulses()
        if idx is None:
            return
        if not sig.can_iq():
            error_box(self, self.TITLE, "La captura no tiene canales I/Q (o i16): no se puede hacer intrapulso")
            return
        if self.order != list(idx):
            self.order = list(idx)
            self.results.clear()
        prog = QtWidgets.QProgressDialog("Analizando pulsos…", "Abortar", 0, len(positions), self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(400)
        last = None
        for k, pos in enumerate(positions):
            if prog.wasCanceled():
                break
            prog.setValue(k)
            QtWidgets.QApplication.processEvents()
            raw = int(idx[pos])
            r = self._one(sig, raw)
            if r is not None:
                self.results[raw] = r
                last = raw
        prog.setValue(len(positions))
        self._fill_table()
        self._summary()
        if last is not None:
            self.show_pulse(last)

    def analyze(self):
        n = self.indices().size
        a = min(self.first.value(), max(n, 1)) - 1
        self._next = a + self.npul.value()
        self._run(list(range(a, min(n, a + self.npul.value()))))

    def step(self):
        n = self.indices().size
        if self._next < self.first.value() - 1 or self._next >= n:
            self._next = self.first.value() - 1
        self._run([self._next])
        self._next += 1

    def analyze_all(self):
        self._run(list(range(self.indices().size)))

    # --------------------------------------------------------------- vistas
    def _fill_table(self):
        rows = [r for r in self.order if r in self.results]
        self.table.blockSignals(True)
        self.table.setRowCount(len(rows))
        toa = self.main.prj.pdw.get("toa")
        for i, raw in enumerate(rows):
            r = self.results[raw]
            vals = [raw + 1, f"{toa[raw]:.3f}", f"{r.ancho:.3f}", r.texto, f"{r.f_min:.3f}", f"{r.f_med:.3f}",
                    f"{r.f_max:.3f}", f"{r.barker_corr:.2f}"]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(str(v))
                it.setData(Qt.UserRole, raw)
                self.table.setItem(i, c, it)
        self.table.blockSignals(False)

    def _row_selected(self):
        items = self.table.selectedItems()
        if items:
            self.show_pulse(items[0].data(Qt.UserRole))

    def show_pulse(self, raw: int):
        r = self.results.get(raw)
        if r is None:
            return
        self.cur_lbl.setText(f"Pulso {raw + 1} · PW {r.ancho:.3f} µs · TTC {r.texto} · "
                             f"F {r.f_min:.2f} / {r.f_med:.2f} / {r.f_max:.2f} MHz")
        t = np.arange(r.s.size) / r.Fm
        for p in (self.p_iq, self.p_fft, self.p_f, self.p_const, self.p_fase, self.p_xc):
            p.clear()
        self.p_iq.plot(t, r.s.real, pen=pg.mkPen(BLUE))
        self.p_iq.plot(t, r.s.imag, pen=pg.mkPen(RED))
        Se, S2e, f = IN.psd_pulso(r.s, r.Fm, 1024, 0.01, 0.5)
        self.p_fft.plot(f, Se, pen=pg.mkPen(BLUE))
        self.p_fft.plot(f, S2e, pen=pg.mkPen(RED))
        self.p_f.plot(t, r.F, pen=pg.mkPen(BLUE))
        self.p_f.plot(t, r.Ff, pen=pg.mkPen(RED, width=2))
        self.p_const.plot(r.s.real, r.s.imag, pen=pg.mkPen(qcolor(CYAN, 0.6)))
        self.p_fase.plot(t, r.fase * 180 / np.pi, pen=pg.mkPen(ORANGE))
        self.p_fase.setYRange(-5, 185)
        xc = IN.xcorr_intra(r.s)
        tx = (np.arange(xc.size) - (xc.size - 1) / 2) / r.Fm
        self.p_xc.plot(tx, xc.real, pen=pg.mkPen(BLUE))
        self.p_xc.plot(tx, np.abs(xc), pen=pg.mkPen(RED))

    def _summary(self):
        if not self.results:
            return
        toa = self.main.prj.pdw.get("toa")
        raws = np.array(sorted(self.results))
        ttc = np.array([self.results[r].ttc for r in raws])
        self.p_sum_ttc.clear()
        self.p_sum_ttc.plot(toa[raws], ttc, pen=None, symbol="o", symbolSize=6, symbolBrush=BLUE, symbolPen=None)
        ax = self.p_sum_ttc.getAxis("left")
        ax.setTicks([[(c, IN.TTC_TEXT.get(c, str(c))) for c in sorted(set(ttc.tolist()))]])
        self.p_sum_f.clear()
        for key, col in (("f_min", CYAN), ("f_med", BLUE), ("f_max", ORANGE)):
            v = np.array([getattr(self.results[r], key) for r in raws])
            self.p_sum_f.plot(toa[raws], v, pen=None, symbol="o", symbolSize=5, symbolBrush=col, symbolPen=None)
        codes, cnt = np.unique(ttc, return_counts=True)
        self.sum_lbl.setText(f"{raws.size} pulsos analizados: " +
                             ", ".join(f"{IN.TTC_TEXT.get(int(c), c)} {n}" for c, n in zip(codes, cnt)))

    # -------------------------------------------------------------- salidas
    def _by_code(self):
        d: dict[int, list[int]] = {}
        for raw, r in self.results.items():
            d.setdefault(r.ttc, []).append(raw)
        return d

    def _layers(self):
        if not self.results:
            error_box(self, self.TITLE, "No hay pulsos analizados")
            return
        for code, raws in sorted(self._by_code().items()):
            self.main.layer_from_indices(f"Intra_{IN.TTC_TEXT.get(code, code)}", np.array(sorted(raws)),
                                         f"intrapulso TTC {code}", move=self.move_chk.isChecked())

    def _select(self):
        if self.results:
            self.main.set_selection(np.array(sorted(self.results)))

    def _store(self):
        if not self.results:
            return
        d = self._by_code()
        f = np.array([r.f_med for r in self.results.values()])
        self.store("Intrapulso", {"pulsos_analizados": len(self.results),
                                  "tipos": {IN.TTC_TEXT.get(c, str(c)): len(v) for c, v in sorted(d.items())},
                                  "f_media_MHz": float(np.mean(f)), "f_min_MHz": float(np.min(f)),
                                  "f_max_MHz": float(np.max(f))})


# ====================================================== FORMA DE PULSO / PENDIENTES
class SlopesDialog(SignalDialog):
    TITLE = "Forma de pulso y pendientes"
    TOOLS = ["Pendientes", "Formas: superpuestas", "Formas: lineal", "Formas: cascada", "Formas: plano",
             "Gálibos", "Histogramas"]

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.shapes = None
        g = QtWidgets.QHBoxLayout()
        g.addWidget(QtWidgets.QLabel("Origen (pulso):"))
        self.first = QtWidgets.QSpinBox()
        self.first.setRange(1, 10_000_000)
        g.addWidget(self.first)
        g.addWidget(QtWidgets.QLabel("Nº pulsos:"))
        self.npul = QtWidgets.QSpinBox()
        self.npul.setRange(1, 100000)
        self.npul.setValue(25)
        g.addWidget(self.npul)
        for txt, d in (("◀ Retroceso", -1), ("Avance ▶", 1)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(lambda _=False, d=d: self._move(d))
            g.addWidget(b)
        g.addWidget(QtWidgets.QLabel("Margen:"))
        self.mxpw = spin(0, 100, 1.0, 2, 0.5, " µs")
        g.addWidget(self.mxpw)
        g.addWidget(QtWidgets.QLabel("Niveles:"))
        self.pts_ = spin(1, 99, 80, 0, 5, " %")
        self.ptb_ = spin(1, 99, 20, 0, 5, " %")
        g.addWidget(self.pts_)
        g.addWidget(self.ptb_)
        g.addWidget(QtWidgets.QLabel("Herramienta:"))
        self.tool = QtWidgets.QComboBox()
        self.tool.addItems(self.TOOLS)
        self.tool.currentIndexChanged.connect(self.draw)
        g.addWidget(self.tool)
        b = QtWidgets.QPushButton("Ejecutar")
        b.clicked.connect(self.run)
        g.addWidget(b)
        self.root.addLayout(g)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        self.plot = small_plot("")
        split.addWidget(self.plot)
        self.txt = QtWidgets.QPlainTextEdit()
        self.txt.setReadOnly(True)
        self.txt.setStyleSheet("font-family: Consolas, monospace")
        split.addWidget(self.txt)
        split.setSizes([900, 380])
        self.root.addWidget(split, 1)
        out = QtWidgets.QHBoxLayout()
        out.addStretch(1)
        for txt, fn in (("Resultados", self._results), ("Guardar resultado", self._store)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            out.addWidget(b)
        self.root.addLayout(out)
        self.img = None

    def _move(self, d):
        n = self.indices().size
        f = self.first.value() + d * self.npul.value()
        if f < 1 or f > n:
            self.main.statusBar().showMessage("No hay más pulsos en ese sentido", 3000)
            return
        self.first.setValue(f)
        self.run()

    def _range(self, n):
        a = min(self.first.value(), n) - 1
        return np.arange(a, min(n, a + self.npul.value()))

    @busy
    def run(self):
        idx, sig = self.pulses()
        if idx is None:
            return
        if not sig.has("AM"):
            error_box(self, self.TITLE, "La captura no tiene canal AM")
            return
        sel = idx[self._range(idx.size)]
        self.sel = sel
        pdw = self.main.prj.pdw
        self.shapes = SL.tsb_pulsos(sig, pdw.get("toa")[sel], pdw.get("pw")[sel], self.mxpw.value(),
                                    self.pts_.value(), self.ptb_.value())
        self.set_info(f"pulsos {self.first.value()}–{self.first.value() + sel.size - 1} de {idx.size}")
        self.draw()

    def draw(self):
        sh = self.shapes
        if sh is None:
            return
        p = self.plot
        p.clear()
        if self.img is not None:
            self.img = None
        tool = self.tool.currentIndex()
        n = sh.pulses.shape[0]
        if tool == 0:
            (s90, s50, s10), (b90, b50, b10) = SL.tsb_pendientes(sh.pts, sh.ptb)
            x = np.arange(1, n + 1)
            for lo, hi, sgn in ((s10, s90, 1), (b10, b90, -1)):
                if np.isfinite(lo):
                    p.addItem(pg.FillBetweenItem(pg.PlotCurveItem([1, n], [sgn * lo] * 2),
                                                 pg.PlotCurveItem([1, n], [sgn * hi] * 2), brush=qcolor("#ffffcf", 0.25)))
            p.plot(x, sh.pts, pen=pg.mkPen(BLUE, style=Qt.DotLine), symbol="o", symbolSize=4, symbolBrush=BLUE)
            p.plot(x, -sh.ptb, pen=pg.mkPen(BLUE, style=Qt.DotLine), symbol="o", symbolSize=4, symbolBrush=BLUE)
            from pulpro.analysis.dsp import filtmed
            p.plot(x, filtmed(np.nan_to_num(sh.pts), 5), pen=pg.mkPen(RED, width=2))
            p.plot(x, -filtmed(np.nan_to_num(sh.ptb), 5), pen=pg.mkPen(RED, width=2))
            p.setTitle(f"Subida (90-50-10 %) = [{s90:.2f} {s50:.2f} {s10:.2f}] · bajada = [{b90:.2f} {b50:.2f} {b10:.2f}] µs/V",
                       color="#9fc5ff")
            p.setLabel("bottom", "pulso")
            p.setLabel("left", "µs/V  (subida + / bajada −)")
        elif tool in (1, 2, 3, 4):
            D = max(int(np.floor(sh.Fm / 50)), 1)
            P = sh.pulses[:, ::D]
            t = sh.t[::D]
            p.setLabel("bottom", "µs")
            p.setLabel("left", "V")
            if tool == 1:
                for k in range(n):
                    p.plot(t, P[k], pen=pg.mkPen(pg.intColor(k, hues=max(n, 3))))
                p.setTitle("Representación superpuesta de pulsos", color="#9fc5ff")
            elif tool == 2:
                flat = np.nan_to_num(P).ravel()
                tt = np.arange(flat.size) / sh.Fm * D
                p.plot(tt, flat, pen=pg.mkPen(BLUE))
                for k in range(n + 1):
                    p.plot([k * P.shape[1] / sh.Fm * D] * 2, [0, 1], pen=pg.mkPen(RED))
                p.setTitle("Representación lineal de pulsos", color="#9fc5ff")
            elif tool == 3:
                step = np.nanmax(np.abs(P)) * 0.15 if np.isfinite(np.nanmax(np.abs(P))) else 0.1
                for k in range(n):
                    p.plot(t + k * (t[-1] - t[0]) * 0.01, P[k] + k * step,
                           pen=pg.mkPen(pg.intColor(k, hues=max(n, 3))))
                p.setTitle("Representación en cascada de pulsos", color="#9fc5ff")
                p.setLabel("left", "V (desplazado por pulso)")
            else:
                self.img = pg.ImageItem(np.nan_to_num(P).T)
                self.img.setRect(QtCore.QRectF(t[0], 0.5, t[-1] - t[0], n))
                self.img.setColorMap(pg.colormap.get("viridis"))
                p.addItem(self.img)
                p.setTitle("Representación en plano de pulsos", color="#9fc5ff")
                p.setLabel("left", "pulso")
        elif tool == 5:
            for k in range(n):
                p.plot(sh.t, sh.pulses[k], pen=pg.mkPen(qcolor(BLUE, 0.6)))
            m = sh.marks
            if np.isfinite(m.get("mx_mi", np.nan)):
                fill = qcolor("#ffffcf", 0.3)
                lo = -0.1
                for xs, ys in (([m["mx_mi"], m["mx_mi"], m["mn_mf"], m["mn_mf"]], [lo, m["mn_pa"], m["mn_pa"], lo]),
                               ([sh.t[0], m["mn_mi"], m["mn_mi"], sh.t[0]],
                                [m["mx_pa"], m["mx_pa"], m["MX_pa"] * 1.1, m["MX_pa"] * 1.1]),
                               ([m["mx_mf"], sh.t[-1], sh.t[-1], m["mx_mf"]],
                                [m["mx_pa"], m["mx_pa"], m["MX_pa"] * 1.1, m["MX_pa"] * 1.1])):
                    poly = QtWidgets.QGraphicsPolygonItem(
                        pg.QtGui.QPolygonF([QtCore.QPointF(float(a), float(b)) for a, b in zip(xs, ys)]))
                    poly.setBrush(fill)
                    pen = pg.mkPen("#e6d35c")
                    pen.setCosmetic(True)
                    poly.setPen(pen)
                    p.addItem(poly)
            p.setTitle("Gálibos de pulsos", color="#9fc5ff")
            p.setLabel("bottom", "µs")
            p.setLabel("left", "V")
        else:
            bins = np.arange(0, 1.05 + 1e-9, 0.05)
            h1, e = np.histogram(sh.pts[np.isfinite(sh.pts)], bins=np.r_[bins - 0.025, bins[-1] + 0.025])
            h2, _ = np.histogram(sh.ptb[np.isfinite(sh.ptb)], bins=np.r_[bins - 0.025, bins[-1] + 0.025])
            p.addItem(pg.BarGraphItem(x=bins, width=0.05, height=h1 / max(n, 1), brush=qcolor(BLUE, .85), pen=None))
            p.addItem(pg.BarGraphItem(x=bins, width=0.05, height=-h2 / max(n, 1), brush=qcolor(RED, .85), pen=None))
            ks, kb = int(np.argmax(h1)), int(np.argmax(h2))
            p.setTitle(f"Histograma de subida: {bins[ks]:.2f} µs/V (azul) · bajada: {bins[kb]:.2f} µs/V (rojo)",
                       color="#9fc5ff")
            p.setLabel("bottom", "µs/V")
            p.setLabel("left", "fracción de pulsos")
        p.autoRange()

    def _results(self):
        if self.shapes is None:
            self.run()
        if self.shapes is None:
            return
        self._res = SL.tsb_result(self.shapes, self.main.prj.pdw.get("pw")[self.sel])
        self.txt.setPlainText(self._res["texto"])

    def _store(self):
        if getattr(self, "_res", None) is None:
            self._results()
        r = getattr(self, "_res", None)
        if r and r.get("totales"):
            t = r["totales"]
            self.store("Forma de pulso", {"pulsos": int(self.sel.size),
                                          **{f"{k}_max_med_min": [round(float(v), 4) for v in t[k]] for k in t}})
