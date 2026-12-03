"""Simulador intrapulso (appsimintra) y simulador de scan de antena (appsimscan) de SITRADISER."""
from __future__ import annotations

from contextlib import contextmanager

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets

from pulpro.analysis import intra as IN
from pulpro.gui.ecm_dialogs import BLUE, GREEN, ORANGE, RED, spin
from pulpro.gui.widgets import error_box, plain_axes
from pulpro.sim import intra as SI
from pulpro.sim import scan_sim as SS

Qt = QtCore.Qt


@contextmanager
def _wait():
    QtWidgets.QApplication.setOverrideCursor(Qt.WaitCursor)
    try:
        yield
    finally:
        QtWidgets.QApplication.restoreOverrideCursor()

# nombres del desplegable del original (appsimintra.fig)
MOD_NAMES = ["FM_CW", "FM_chirp_continua", "FM_chirp_discreta", "FM_no_lineal", "FM_costas", "PS_Barker",
             "PS_Pseudoaleatoria", "PS_Frank", "PS_P1", "PS_P2", "PS_P3", "PS_P4", "AP_Huffman"]
SIM_FM = ["/", "/\\", "\\/", "\\"]
SIM_BARKER = [">", "<"]
SIM_PX = ["/", "\\"]


def _plot(title, xl="", yl=""):
    p = pg.PlotWidget(title=title)
    p.showGrid(x=True, y=True, alpha=0.25)
    plain_axes(p.getPlotItem())
    p.setLabel("bottom", xl)
    p.setLabel("left", yl)
    return p


def _box(title):
    g = QtWidgets.QGroupBox(title)
    f = QtWidgets.QFormLayout(g)
    return g, f


# ====================================================================== intrapulso
class IntraSimDialog(QtWidgets.QDialog):
    """Genera un pulso con la modulación elegida (genintra.m) y lo analiza (res_sim_intra.m)."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Simulador intrapulso")
        self.resize(1300, 820)
        self.s = None
        self.gen: dict = {}
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        g1, f1 = _box("Parámetros del pulso")
        self.tipo = QtWidgets.QComboBox()
        for k, n in enumerate(MOD_NAMES):
            self.tipo.addItem(n, k)
            self.tipo.setItemData(k, SI.TIPOS[k], Qt.ToolTipRole)
        self.tipo.currentIndexChanged.connect(self._tipo_changed)
        f1.addRow("Modulación", self.tipo)
        self.pw = spin(0.1, 100, 5.0, 1, 0.1, " µs")
        f1.addRow("PW", self.pw)
        self.bw = spin(0, 25, 0.0, 1, 0.1, " MHz")
        f1.addRow("BW", self.bw)
        self.nniv = QtWidgets.QLineEdit()
        f1.addRow("Nº niveles", self.nniv)
        self.sim = QtWidgets.QComboBox()
        f1.addRow("Simetría", self.sim)
        left.addWidget(g1)
        g2, f2 = _box("Parámetros de generación")
        self.fm = spin(10, 500, 50, 0, 1, " MHz")
        f2.addRow("Fr. muestreo", self.fm)
        self.snr = spin(-10, 50, 40, 1, 0.5, " dB")
        f2.addRow("SNR", self.snr)
        self.bord = spin(0, 10, 0, 1, 0.1, " µs")
        f2.addRow("Borde lateral", self.bord)
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(-1, 1_000_000)
        self.seed.setValue(-1)
        self.seed.setSpecialValueText("aleatoria")
        self.seed.setToolTip("Mejora de PULPRO: con una semilla fija el ruido y los códigos aleatorios se repiten")
        f2.addRow("Semilla", self.seed)
        left.addWidget(g2)
        g3, f3 = _box("Parámetros de perturbación y análisis")
        self.fdes = spin(-10, 10, 0, 1, 0.1, " MHz")
        f3.addRow("Fr. desintonía", self.fdes)
        self.lfilt = spin(0, 10, 0.5, 1, 0.1, " µs")
        f3.addRow("Long. filtro fr. inst.", self.lfilt)
        self.filt = QtWidgets.QCheckBox("Filtrado en pulso")
        f3.addRow(self.filt)
        left.addWidget(g3)
        bl = QtWidgets.QHBoxLayout()
        self.b_sim = QtWidgets.QPushButton("Simular")
        self.b_sim.clicked.connect(self.simulate)
        self.b_ana = QtWidgets.QPushButton("Analizar")
        self.b_ana.setEnabled(False)
        self.b_ana.clicked.connect(self.analyze)
        bl.addWidget(self.b_sim)
        bl.addWidget(self.b_ana)
        left.addLayout(bl)
        self.b_all = QtWidgets.QPushButton("Probar todas las modulaciones")
        self.b_all.setToolTip("Mejora de PULPRO: simula y analiza las 13 modulaciones con estos parámetros")
        self.b_all.clicked.connect(self.test_all)
        left.addWidget(self.b_all)
        left.addWidget(QtWidgets.QLabel("Resultados"))
        self.res = QtWidgets.QPlainTextEdit()
        self.res.setReadOnly(True)
        self.res.setStyleSheet("font-family: Consolas, monospace;")
        left.addWidget(self.res, 1)
        close = QtWidgets.QPushButton("Cerrar")
        close.clicked.connect(self.close)
        left.addWidget(close)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(360)
        lay.addWidget(lw)
        self.stack = QtWidgets.QStackedWidget()
        self.p_gen = _plot("Señal intrapulso: I (rojo), Q (azul)", "t (µs)", "V")
        self.stack.addWidget(self.p_gen)
        gw = QtWidgets.QWidget()
        grid = QtWidgets.QGridLayout(gw)
        self.p_a = _plot("Amplitud instantánea", "t (µs)", "V")
        self.p_s = _plot("FFT (azul) + FFT² (rojo)", "Frecuencia (MHz)", "nivel")
        self.p_f = _plot("Frecuencia instantánea", "t (µs)", "MHz")
        self.p_p = _plot("Fase instantánea", "t (µs)", "rad")
        for k, p in enumerate((self.p_a, self.p_s, self.p_f, self.p_p)):
            grid.addWidget(p, k // 2, k % 2)
        self.stack.addWidget(gw)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Modulación simulada", "Simetría", "N", "TTC detectado",
                                              "F mín (MHz)", "F media", "F máx"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.stack.addWidget(self.table)
        lay.addWidget(self.stack, 1)
        self._tipo_changed()

    # ------------------------------------------------------------------ controles
    def _tipo_changed(self):
        """Mismos estados que STTC_pop_TipoModulacion_Callback."""
        t = self.tipo.currentData()
        self.sim.clear()
        if t == 0:
            self.bw.setEnabled(False)
            self.nniv.setEnabled(False)
            self.nniv.setText("1")
            self.sim.setEnabled(False)
        elif t in (1, 3):
            self.bw.setEnabled(True)
            self.nniv.setEnabled(False)
            self.nniv.setText("")
            self.sim.setEnabled(True)
            self.sim.addItems(SIM_FM)
        elif t == 2:
            self.bw.setEnabled(True)
            self.nniv.setEnabled(True)
            self.nniv.setText("")
            self.sim.setEnabled(True)
            self.sim.addItems(SIM_FM)
        elif t == 4:
            self.bw.setEnabled(True)
            self.nniv.setEnabled(True)
            self.nniv.setText("11")
            self.sim.setEnabled(False)
        elif t in (5, 12):
            self.bw.setEnabled(False)
            self.nniv.setEnabled(True)
            self.nniv.setText("")
            self.sim.setEnabled(True)
            self.sim.addItems(SIM_BARKER)
        elif t == 6:
            self.bw.setEnabled(False)
            self.nniv.setEnabled(True)
            self.nniv.setText("")
            self.sim.setEnabled(False)
        else:
            self.bw.setEnabled(False)
            self.nniv.setEnabled(True)
            self.nniv.setText("")
            self.sim.setEnabled(True)
            self.sim.addItems(SIM_PX)
        self.b_ana.setEnabled(False)

    def _rng(self):
        return np.random.default_rng(None if self.seed.value() < 0 else self.seed.value())

    def _cfg(self) -> SI.IntraCfg:
        t = self.tipo.currentData()
        txt = self.nniv.text().strip()
        if t in SI.NEED_N and not txt:
            raise ValueError("Se debe introducir el número de niveles")
        try:
            n = int(float(txt)) if txt else 1
        except ValueError:
            raise ValueError("Número de niveles no válido") from None
        if n < 0:
            raise ValueError("El número de niveles debe ser positivo")
        sim = self.sim.currentText() if self.sim.isEnabled() else ("/" if t != 5 else ">")
        if t in (1, 2, 3) and self.bw.value() <= 0:
            raise ValueError("El valor de ancho de banda debe ser mayor que cero")
        return SI.IntraCfg(t, self.bw.value(), n, sim or "/")

    # ------------------------------------------------------------------ acciones
    def simulate(self):
        try:
            cfg = self._cfg()
            self.s = SI.genintra(cfg, self.pw.value(), self.fm.value(), self.fdes.value(), self.snr.value(),
                                 self.bord.value(), self._rng())
        except ValueError as e:
            error_box(self, "Simulador intrapulso", e)
            return
        self.gen = dict(cfg=cfg, pw=self.pw.value(), Fm=self.fm.value(), bord=self.bord.value())
        self.res.setPlainText("")
        t = np.arange(self.s.size) / self.gen["Fm"]
        p = self.p_gen
        p.clear()
        p.plot(t, self.s.real, pen=pg.mkPen(RED))
        p.plot(t, self.s.imag, pen=pg.mkPen(BLUE))
        a = max(1.1, float(np.abs(self.s.real).max()), float(np.abs(self.s.imag).max()))
        p.setYRange(-a, a)
        self.stack.setCurrentIndex(0)
        self.b_ana.setEnabled(True)

    def _analyze(self, s, g) -> IN.IntraResult:
        Fm = g["Fm"]
        ni = max(int(np.floor(g["bord"] * Fm)), 1)
        nf = min(s.size, int(np.ceil((g["bord"] + g["pw"]) * Fm)))
        return IN.ana_intra(s[ni - 1:nf], Fm, max(self.lfilt.value(), 1 / Fm), self.filt.isChecked(), 0.05, 2.0, 0.0)

    def analyze(self):
        if self.s is None:
            return
        r = self._analyze(self.s, self.gen)
        Fm = self.gen["Fm"]
        t = np.arange(r.s.size) / Fm
        for p in (self.p_a, self.p_s, self.p_f, self.p_p):
            p.clear()
        self.p_a.plot(t, r.s.real, pen=pg.mkPen(RED))
        self.p_a.plot(t, r.s.imag, pen=pg.mkPen(BLUE))
        from scipy.ndimage import uniform_filter1d
        self.p_a.plot(t, uniform_filter1d(np.abs(r.s), 3), pen=pg.mkPen(GREEN, width=2))
        Se, S2e, f = IN.psd_pulso(r.s, Fm, 1024, 0.01, 0.5)
        self.p_s.plot(f, Se, pen=pg.mkPen(BLUE))
        self.p_s.plot(f, S2e, pen=pg.mkPen(RED))
        self.p_f.plot(t, r.F, pen=pg.mkPen(BLUE))
        self.p_f.plot(t, r.Ff, pen=pg.mkPen(RED, width=2))
        self.p_f.setYRange(-Fm / 2, Fm / 2)
        self.p_p.plot(t, r.fase, pen=pg.mkPen(ORANGE), symbol="o", symbolSize=3, symbolBrush=ORANGE)
        self.p_p.setYRange(0, np.pi)
        self.stack.setCurrentIndex(1)
        self.res.setPlainText(self._text(r))

    @staticmethod
    def _text(r: IN.IntraResult) -> str:
        return (f"TTC : {r.texto}\n"
                f"   Frec_Min (MHz): {r.f_min:.2f}\n"
                f"   Frec_Med (MHz): {r.f_med:.2f}\n"
                f"   Frec_Max (MHz): {r.f_max:.2f}\n"
                f"   PW (µs).......: {r.ancho:.1f}\n"
                + (f"   Corr. Barker..: {r.barker_corr:.3f}\n" if r.mod == 1 else ""))

    def test_all(self):
        """Una pasada por cada modulación (y simetría) con los parámetros de generación actuales."""
        rows = []
        bw = self.bw.value() or 10.0
        cases = [(0, "-", 1), (1, "/", 0), (1, "\\", 0), (1, "/\\", 0), (1, "\\/", 0), (2, "/", 5), (3, "/", 0),
                 (4, "-", 11), (5, ">", 13), (5, ">", 7), (6, "-", 16), (7, "/", 4), (8, "/", 4), (9, "/", 4),
                 (10, "/", 4), (11, "/", 4), (12, ">", 13)]
        with _wait():
            for t, sim, n in cases:
                cfg = SI.IntraCfg(t, bw if t in SI.NEED_BW else 0.0, max(n, 1), sim if sim != "-" else "/")
                pw = max(self.pw.value(), 2.0)
                g = dict(cfg=cfg, pw=pw, Fm=self.fm.value(), bord=self.bord.value())
                s = SI.genintra(cfg, pw, g["Fm"], self.fdes.value(), self.snr.value(), g["bord"], self._rng())
                r = self._analyze(s, g)
                rows.append((MOD_NAMES[t], sim, str(n) if t in SI.NEED_N else "—", r.texto,
                             f"{r.f_min:.2f}", f"{r.f_med:.2f}", f"{r.f_max:.2f}"))
        self.table.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                self.table.setItem(i, j, QtWidgets.QTableWidgetItem(v))
        self.stack.setCurrentIndex(2)
        self.res.setPlainText(f"{len(rows)} modulaciones · PW ≥ 2 µs · BW {bw:g} MHz · Fm {self.fm.value():g} MHz · "
                              f"SNR {self.snr.value():g} dB")


# ====================================================================== scan
class ScanSimDialog(QtWidgets.QDialog):
    """Cinemática del scan y nivel recibido (appsimscan) + tren de pulsos para el análisis de scan."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Simulador de scan de antena")
        self.resize(1350, 860)
        self.run = None
        self._k = 0
        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self._frame)
        lay = QtWidgets.QHBoxLayout(self)
        left = QtWidgets.QVBoxLayout()
        g1, f1 = _box("Simulación")
        self.tipo = QtWidgets.QComboBox()
        self.tipo.addItems(SS.SCAN_TIPOS)
        self.tipo.setCurrentIndex(3)
        self.tipo.currentIndexChanged.connect(self._tipo_changed)
        f1.addRow("Tipo de scan", self.tipo)
        self.per = spin(0.001, 1000, 1.0, 3, 0.1, " s")
        f1.addRow("Periodo de scan", self.per)
        self.dur = spin(0.01, 3600, 3.0, 2, 1, " s")
        f1.addRow("Duración", self.dur)
        left.addWidget(g1)
        g2, f2 = _box("Parámetros del transmisor")
        self.haz = spin(0.1, 90, 10, 1, 0.5, " º")
        f2.addRow("Ancho de haz", self.haz)
        self.sector = spin(0, 360, 90, 1, 1, " º")
        f2.addRow("Ancho de sector", self.sector)
        self.niv = QtWidgets.QSpinBox()
        self.niv.setRange(1, 10)
        self.niv.setValue(4)
        f2.addRow("Nº niveles", self.niv)
        left.addWidget(g2)
        g3, f3 = _box("Apuntamiento")
        self.dtx = spin(0, 360, 0, 1, 1, " º")
        f3.addRow("Direc. TX", self.dtx)
        self.drx = spin(0, 360, 0, 1, 1, " º")
        f3.addRow("Direc. RX", self.drx)
        left.addWidget(g3)
        g4, f4 = _box("Tren de pulsos (PULPRO)")
        self.pri = spin(1, 1e6, 1000, 1, 100, " µs")
        f4.addRow("PRI", self.pri)
        self.jit = spin(0, 50, 0, 1, 1, " %")
        f4.addRow("Jitter de PRI", self.jit)
        self.noise = spin(0, 20, 0, 1, 0.5, " dB")
        f4.addRow("Ruido de amplitud (σ)", self.noise)
        self.floor = spin(-100, -1, -15, 1, 1, " dB")
        self.floor.setToolTip("Nivel mínimo respecto al pico del haz (el original usaba −15 dB)")
        f4.addRow("Suelo / sensibilidad", self.floor)
        self.keep = QtWidgets.QCheckBox("Recibir siempre (suelo del original)")
        self.keep.setToolTip("SITRADISER recibía todos los pulsos, los de fuera del haz con el suelo de −15 dB. "
                             "Sin marcar, los pulsos por debajo del suelo se pierden, como en un receptor real "
                             "(el análisis de scan espera ceros fuera de los lóbulos)")
        f4.addRow(self.keep)
        left.addWidget(g4)
        grid = QtWidgets.QGridLayout()
        btns = [("Ejecutar", self.execute), ("Abortar", self.abort), ("Analizar scan (kurtosis)", self.analyze),
                ("Abrir en el editor", self.open_editor), ("Probar el clasificador con todos los tipos", self.test_all)]
        self.btn = {}
        for k, (txt, fn) in enumerate(btns):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            self.btn[txt] = b
            if k < 4:
                grid.addWidget(b, k // 2, k % 2)
            else:
                grid.addWidget(b, 2, 0, 1, 2)
        self.btn["Abortar"].setEnabled(False)
        left.addLayout(grid)
        self.res = QtWidgets.QPlainTextEdit()
        self.res.setReadOnly(True)
        self.res.setStyleSheet("font-family: Consolas, monospace;")
        left.addWidget(self.res, 1)
        close = QtWidgets.QPushButton("Cerrar")
        close.clicked.connect(self.close)
        left.addWidget(close)
        lw = QtWidgets.QWidget()
        lw.setLayout(left)
        lw.setFixedWidth(380)
        lay.addWidget(lw)
        self.tabs = QtWidgets.QTabWidget()
        sim = QtWidgets.QWidget()
        sg = QtWidgets.QGridLayout(sim)
        self.p_top = _plot("", "x", "y")
        self.p_top.setAspectLocked(True)
        self.p_top.setXRange(-1.2, 1.2)
        self.p_top.setYRange(-1.2, 1.2)
        self.p_lvl = _plot("Nivel de recepción", "t (s)", "Amplitud (dB)")
        self.p_pul = _plot("Tren de pulsos: PA de cada pulso", "TOA (s)", "PA (V)")
        self.p_top.setMinimumWidth(430)
        sg.addWidget(self.p_top, 0, 0, 2, 1)
        sg.addWidget(self.p_lvl, 0, 1)
        sg.addWidget(self.p_pul, 1, 1)
        sg.setColumnStretch(0, 1)
        sg.setColumnStretch(1, 1)
        self.tabs.addTab(sim, "Simulación")
        self.p_prof = _plot("Periodo promediado (perfil del clasificador)", "t (s)", "PA normalizada")
        self.tabs.addTab(self.p_prof, "Análisis")
        self.table = QtWidgets.QTableWidget(0, 8)
        self.table.setHorizontalHeaderLabels(["Tipo simulado", "Periodo real (s)", "Periodo estimado", "Tipo estimado",
                                              "Esperado", "Kurtosis", "Lóbulos", "Acierto"])
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.tabs.addTab(self.table, "Prueba del clasificador")
        lay.addWidget(self.tabs, 1)
        self._tipo_changed()

    def _tipo_changed(self):
        t = self.tipo.currentIndex()
        self.niv.setEnabled(t in (2, 5, 6))
        self.sector.setEnabled(t in (3, 4, 5, 6, 7))
        self.per.setEnabled(t != 0)

    def cfg(self) -> SS.ScanCfg:
        return SS.ScanCfg(tipo=self.tipo.currentIndex(), periodo_s=self.per.value(), haz_deg=self.haz.value(),
                          dur_s=self.dur.value(), dir_rx_deg=self.drx.value(), niveles=self.niv.value(),
                          dir_tx_deg=self.dtx.value(), sector_deg=self.sector.value(), pri_us=self.pri.value(),
                          jitter_pct=self.jit.value(), ruido_db=self.noise.value(), suelo_db=self.floor.value(),
                          perder_bajo_suelo=not self.keep.isChecked())

    # ------------------------------------------------------------------ simulación
    def _simulate(self) -> bool:
        c = self.cfg()
        e = c.validate()
        if e:
            error_box(self, "Simulador de scan", "\n".join(e))
            return False
        with _wait():
            self.run = SS.simulate(c)
        return True

    def execute(self, animate: bool = True):
        if not self._simulate():
            return
        r = self.run
        self.p_pul.clear()
        if r.toa_us.size:
            self.p_pul.plot(r.toa_us / 1e6, r.pa_v, pen=None, symbol="o", symbolSize=3,
                            symbolBrush=pg.mkBrush(BLUE), symbolPen=None)
        self.res.setPlainText(f"{r.name}\n{r.toa_us.size} pulsos recibidos"
                              + (f", {r.perdidos} perdidos por debajo del suelo" if r.perdidos else ""))
        self._k = 0
        self.tabs.setCurrentIndex(0)
        if animate:
            self.btn["Ejecutar"].setEnabled(False)
            self.btn["Abortar"].setEnabled(True)
            self.timer.start(30)
        else:
            self._k = r.t.size - 1
            self._draw(self._k)

    def abort(self):
        self.timer.stop()
        self.btn["Ejecutar"].setEnabled(True)
        self.btn["Abortar"].setEnabled(False)

    def _frame(self):
        r = self.run
        if r is None:
            return self.abort()
        self._k = min(self._k + 10, r.t.size - 1)            # como el original: se repinta cada 10 pasos
        self._draw(self._k)
        if self._k >= r.t.size - 1:
            self.abort()

    def _draw(self, n: int):
        r, c = self.run, self.cfg()
        D, A = r.Dt, r.At
        x, y = np.sin(D), np.cos(D)
        top = self.p_top
        top.clear()
        top.setTitle(r.name.replace("Scan ", "").capitalize() + " · vista superior, radio = elevación")
        rad = np.clip(A, 0, None)
        top.plot(x * rad, y * rad, pen=pg.mkPen(BLUE, width=1))
        top.plot([0, x[n] * rad[n]], [0, y[n] * rad[n]], pen=pg.mkPen(RED, width=2), symbol="o",
                 symbolBrush=RED, symbolSize=7)
        pr = np.deg2rad(c.dir_rx_deg)
        top.plot([0, np.sin(pr)], [0, np.cos(pr)], pen=pg.mkPen(GREEN, width=2, style=Qt.DashLine),
                 symbol="x", symbolSize=12, symbolPen=GREEN)
        for txt, pos in (("R", (0, 0)), ("S", (np.sin(pr), np.cos(pr)))):
            t = pg.TextItem(txt, color="w")
            t.setPos(*pos)
            top.addItem(t)
        self.p_lvl.clear()
        self.p_lvl.plot(r.t[:n + 1], r.level[:n + 1], pen=pg.mkPen(RED), symbol="o", symbolSize=3,
                        symbolBrush=RED, symbolPen=None)

    # ------------------------------------------------------------------ análisis
    def analyze(self):
        from pulpro.analysis import scan_ae as AE
        if self.run is None and not self._simulate():
            return
        if self.run.t.size and self._k == 0:
            self.execute(animate=False)
        r, c = self.run, self.cfg()
        if r.toa_us.size < 10:
            error_box(self, "Simulador de scan", "Hay muy pocos pulsos recibidos para analizar el scan")
            return
        tv = SS.true_period(c)
        pmin = 0.01 if c.tipo == 7 else max(0.05, min(0.2, (tv or 1) / 4))
        with _wait(), np.errstate(all="ignore"):
            ests, per, why, typ, _x = AE.analyze(r.toa_us, r.pa_v, pmin=pmin, pmax=max(4 * (tv or 1), 1.0))
        lines = [f"Simulado: {SS.SCAN_TIPOS[c.tipo]}" + (f" · periodo de repetición {tv:g} s" if tv else ""),
                 f"Esperado del clasificador: {' / '.join(SS.EXPECTED[c.tipo])}", ""]
        for e in ests:
            lines.append(f"{e.method:32s} {e.period:.4f} s" if e.period else f"{e.method:32s} —")
        lines.append(f"{'CONSENSO':32s} " + (f"{per:.4f} s" if per else "—") + f"  ({why})")
        self.p_prof.clear()
        if typ is not None:
            lines += ["", f"Tipo estimado : {typ.tipo}", f"Kurtosis      : {typ.kurtosis:.3f}",
                      f"Lóbulos       : {typ.n_beams}", f"Var. amplitud : {typ.amp_var:.3f}",
                      f"Rel. tiempos  : {typ.time_ratio:.3f}",
                      "Acierto       : " + ("SÍ" if typ.tipo in SS.EXPECTED[c.tipo] else "NO")]
            self.p_prof.plot(typ.profile_t, typ.profile, pen=pg.mkPen(BLUE, width=2))
            self.tabs.setCurrentIndex(1)
        self.res.setPlainText("\n".join(lines))

    def open_editor(self):
        from pulpro.core.project import Project
        if self.run is None and not self._simulate():
            return
        if self.run.toa_us.size == 0:
            error_box(self, "Simulador de scan", "No se ha recibido ningún pulso")
            return
        if not self.main._confirm_discard():
            return
        c = self.cfg()
        self.main.load_project_obj(Project(SS.to_pdw(c, self.run)), f"simulación de scan {SS.SCAN_TIPOS[c.tipo]}")
        self.main.log(f"Scan simulado: {SS.SCAN_TIPOS[c.tipo]}, periodo {c.periodo_s:g} s, haz {c.haz_deg:g}º, "
                      f"{self.run.toa_us.size} pulsos. Análisis → Scan para estimarlo.")

    def test_all(self):
        with _wait():
            rows = SS.test_classifier(self.cfg())
        self.table.setRowCount(len(rows))
        ok = 0
        for i, r in enumerate(rows):
            vals = [SS.SCAN_TIPOS[r.tipo], f"{r.periodo_ok:g}" if r.periodo_ok else "—",
                    f"{r.periodo_est:.4f}" if r.periodo_est else "—", r.tipo_est, " / ".join(SS.EXPECTED[r.tipo]),
                    f"{r.kurtosis:.2f}" if r.kurtosis is not None and np.isfinite(r.kurtosis) else "—",
                    str(r.lobulos) if r.lobulos is not None else "—",
                    ("tipo ✓" if r.acierto_tipo else "tipo ✗") + (" · periodo ✓" if r.acierto_periodo else " · periodo ✗")]
            ok += r.acierto_tipo
            for j, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if j == 7:
                    it.setForeground(pg.mkColor(GREEN if r.acierto_tipo and r.acierto_periodo else RED))
                self.table.setItem(i, j, it)
        self.tabs.setCurrentIndex(2)
        self.res.setPlainText(f"Clasificador de scan_ae (kurtosis, lóbulos, amplitud y tiempos): {ok}/{len(rows)} "
                              f"tipos acertados con haz {self.haz.value():g}º, PRI {self.pri.value():g} µs, "
                              f"suelo {self.floor.value():g} dB.\nLa geometría se ajusta por tipo para que sea "
                              "observable (receptor dentro del sector y fuera del centro; en cónico, cerca del eje).")

    def closeEvent(self, ev):
        self.timer.stop()
        super().closeEvent(ev)
