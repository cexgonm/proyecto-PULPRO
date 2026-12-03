"""Ventanas de onda continua: análisis (appcontinuo) y simulador (appsimcw)."""
from __future__ import annotations

import os
import re

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from pulpro.analysis import cw as C
from pulpro.gui.ecm_dialogs import BLUE, ORANGE, RED, spin
from pulpro.gui.widgets import error_box
from pulpro.io.continuous import CW_FILTER, ContinuousSignal, ContinuousWriter
from pulpro.sim.cw import BB, MODS, CwCfg, has_cdw_truth, simulate

OPS = ["Señal y espectro", "Amplitud instantánea", "Frecuencia instantánea", "Fase instantánea", "Trunking (tono)"]
MAX_SEL = 20_000_000


def _plot(title, xl, yl):
    p = pg.PlotWidget(title=title)
    p.setBackground("w")
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel("bottom", xl)
    p.setLabel("left", yl)
    return p


class CwDialog(QtWidgets.QDialog):
    """Análisis de una grabación continua (.cnt, WAV, SigMF, R&S .wv, I/Q binario)."""

    def __init__(self, main, parent=None, path: str | None = None):
        super().__init__(parent or main)
        self.main = main
        self.sig: ContinuousSignal | None = None
        self.result = None                          # (t, v, fs, etiqueta)
        self.setWindowTitle("PULPRO · Análisis de onda continua")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1250, 860)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        self.lbl = QtWidgets.QLabel("Abra una grabación continua")
        self.lbl.setWordWrap(True)
        b = QtWidgets.QPushButton("Abrir…")
        b.clicked.connect(self.choose)
        h.addWidget(self.lbl, 1)
        h.addWidget(QtWidgets.QLabel("RF:"))
        self.rf = spin(0, 1e6, 0, 6, 1, " MHz")
        self.rf.setToolTip("RF de sintonía; una componente a f Hz de la señal digital está en RF − FI + f")
        h.addWidget(self.rf)
        h.addWidget(QtWidgets.QLabel("FI:"))
        self.fi = spin(0, 1e6, 0, 6, 1, " MHz")
        h.addWidget(self.fi)
        h.addWidget(b)
        v.addLayout(h)
        # ---- vista general y selección
        self.p_all = _plot("Vista general (máximo de |x| por tramos): arrastre la región para elegir el tramo",
                           "tiempo (s)", "|x|")
        self.p_all.setMaximumHeight(170)
        self.region = pg.LinearRegionItem([0, 0.01])
        self.region.sigRegionChangeFinished.connect(self._region_moved)
        v.addWidget(self.p_all)
        h = QtWidgets.QHBoxLayout()
        self.t0 = spin(0, 1e7, 0, 6, 0.001, " s")
        self.dur = spin(1e-6, 1e7, 0.01, 6, 0.001, " s")
        for w in (self.t0, self.dur):
            w.valueChanged.connect(self._spins_changed)
        self.op = QtWidgets.QComboBox()
        self.op.addItems(OPS)
        self.nfft = QtWidgets.QComboBox()
        for k in range(8, 19):
            self.nfft.addItem(str(2 ** k), 2 ** k)
        self.nfft.setCurrentIndex(4)
        b = QtWidgets.QPushButton("Procesar")
        b.clicked.connect(self.process)
        for lab, w in (("Inicio:", self.t0), ("Duración:", self.dur), ("Operación:", self.op), ("Puntos FFT:", self.nfft)):
            h.addWidget(QtWidgets.QLabel(lab))
            h.addWidget(w)
        h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        # ---- opciones (como los deslizadores de appcontinuo)
        g = QtWidgets.QGroupBox("Opciones")
        gl = QtWidgets.QHBoxLayout(g)
        self.filt = QtWidgets.QCheckBox("Filtrar banda")
        self.fc = spin(-1e6, 1e6, 0, 6, 0.01, " MHz")
        self.fc.setToolTip("Centro del filtro en RF")
        self.bw = spin(0.001, 1e6, 100, 3, 10, " kHz")
        self.dec = QtWidgets.QCheckBox("Diezmar a banda base")
        self.dc = QtWidgets.QCheckBox("Suprimir continua")
        self.l_amp = QtWidgets.QSpinBox()
        self.l_amp.setRange(1, 4097)
        self.l_amp.setValue(9)
        self.l_frq = QtWidgets.QSpinBox()
        self.l_frq.setRange(3, 513)
        self.l_frq.setValue(15)
        self.order = QtWidgets.QComboBox()
        for t, n in (("1 (portadora)", 1), ("2 (BPSK)", 2), ("4 (QPSK)", 4)):
            self.order.addItem(t, n)
        for lab, w in (("", self.filt), ("centro", self.fc), ("ancho", self.bw), ("", self.dec), ("", self.dc),
                       ("suav. amplitud", self.l_amp), ("filtro frecuencia", self.l_frq), ("orden de fase", self.order)):
            if lab:
                gl.addWidget(QtWidgets.QLabel(lab))
            gl.addWidget(w)
        gl.addStretch(1)
        v.addWidget(g)
        # ---- resultados
        self.p_t = _plot("", "tiempo (s)", "")
        self.p_f = _plot("Espectro", "frecuencia (MHz)", "dB")
        for p in (self.p_t, self.p_f):
            p.getPlotItem().setDownsampling(auto=True, mode="peak")
            p.getPlotItem().setClipToView(True)
        v.addWidget(self.p_t, 3)
        v.addWidget(self.p_f, 2)
        self.res = QtWidgets.QLabel("")
        self.res.setWordWrap(True)
        self.res.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.res)
        h = QtWidgets.QHBoxLayout()
        b1 = QtWidgets.QPushButton("Histograma del resultado")
        b1.clicked.connect(self.histogram)
        b2 = QtWidgets.QPushButton("Guardar el tramo…")
        b2.clicked.connect(self.save_selection)
        b3 = QtWidgets.QPushButton("Extraer NG-CDW…")
        b3.setToolTip("Descriptores NG-CDW (un evento por chirp o por ventana) del tramo o de toda la grabación")
        b3.clicked.connect(self.extract_cdw)
        h.addWidget(b1)
        h.addWidget(b2)
        h.addWidget(b3)
        h.addStretch(1)
        v.addLayout(h)
        if path:
            self.load(path)

    # ------------------------------------------------------------------ fichero
    def choose(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Grabación continua", self.main._dir(), CW_FILTER)
        if p:
            self.load(p)

    def load(self, path: str):
        try:
            self.sig = ContinuousSignal(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Onda continua", e)
            return
        s = self.sig
        self.main._remember(path)
        self.lbl.setText(s.describe())
        self.rf.setValue(s.rf / 1e6)
        self.fi.setValue(s.if_ / 1e6)
        t, a = s.envelope_overview()
        self.p_all.clear()
        self.p_all.plot(t, a, pen=pg.mkPen(BLUE))
        self.p_all.addItem(self.region)
        d = min(s.duration, 2e6 / s.fs)                         # hasta 2 millones de muestras
        self.t0.setMaximum(s.duration)
        self.dur.setMaximum(s.duration)
        self.t0.setValue(0)
        self.dur.setValue(d)
        self.fc.setValue((s.rf - s.if_) / 1e6 + (s.fs / 4 if not s.is_complex else 0) / 1e6)
        self.bw.setValue(s.fs / 10 / 1e3)
        self.process()

    def _spins_changed(self):
        self.region.blockSignals(True)
        self.region.setRegion([self.t0.value(), self.t0.value() + self.dur.value()])
        self.region.blockSignals(False)

    def _region_moved(self):
        a, b = self.region.getRegion()
        for w, val in ((self.t0, max(0.0, a)), (self.dur, max(1e-6, b - a))):
            w.blockSignals(True)
            w.setValue(val)
            w.blockSignals(False)

    def _selection(self):
        s = self.sig
        i0 = int(self.t0.value() * s.fs)
        i1 = min(s.n, i0 + max(16, int(self.dur.value() * s.fs)))
        if i1 - i0 > MAX_SEL:
            i1 = i0 + MAX_SEL
            self.res.setText(f"Tramo limitado a {MAX_SEL:,} muestras".replace(",", "."))
        return i0, s.read(i0, i1)

    # ------------------------------------------------------------------ proceso
    def process(self):
        if self.sig is None:
            return
        s = self.sig
        rf, fi = self.rf.value() * 1e6, self.fi.value() * 1e6
        off = rf - fi
        i0, x = self._selection()
        fs = s.fs
        nfft = self.nfft.currentData()
        if self.dc.isChecked():
            x = x - x.mean()
        if self.filt.isChecked():
            fcb = self.fc.value() * 1e6 - off
            x, fs, f0 = C.band(x, fs, fcb, self.bw.value() * 1e3, decimate=self.dec.isChecked())
            off += f0
        t = i0 / s.fs + np.arange(x.size) / fs
        op = self.op.currentIndex()
        self.p_t.clear()
        self.p_f.clear()
        if op == 0:
            self.p_t.plot(t, np.real(x), pen=pg.mkPen(BLUE))
            if np.iscomplexobj(x):
                self.p_t.plot(t, np.imag(x), pen=pg.mkPen(ORANGE))
            self.p_t.setTitle("Señal (I azul, Q naranja)" if np.iscomplexobj(x) else "Señal")
            f, S = C.spectrum(x, fs, nfft, off)
            self.p_f.plot(f / 1e6, S, pen=pg.mkPen(BLUE))
            self.p_f.setTitle(f"Espectro · pico en {f[np.argmax(S)] / 1e6:.6f} MHz")
            self.p_f.setLabel("bottom", "frecuencia (MHz)")
            self.result = (t, np.real(x), fs, "señal")
        else:
            if op == 1:
                v, lab, que = C.inst_amplitude(x, self.l_amp.value()), "Amplitud instantánea", "la amplitud"
            elif op == 2:
                v, lab, que = ((C.inst_frequency(x, fs, self.l_frq.value()) + off) / 1e6,
                               "Frecuencia instantánea (MHz)", "la frecuencia")
            elif op == 3:
                v, lab, que = C.inst_phase(x, fs, self.order.currentData()), "Fase instantánea (º)", "la fase"
            else:
                f0 = C.carrier(x, fs)
                v, lab, que = (C.trunking(x, fs, f0), f"Tono seguido en {(f0 + off) / 1e6:.6f} MHz (trunking)",
                               "l tono seguido")
            if self.dc.isChecked() and op in (1, 4):
                v = v - v.mean()
            self.p_t.plot(t, v, pen=pg.mkPen(BLUE))
            self.p_t.setTitle(lab)
            f, S, pk = C.modulation_spectrum(v, fs, nfft)
            self.p_f.plot(f, S, pen=pg.mkPen(BLUE))
            self.p_f.addItem(pg.InfiniteLine(pk, angle=90, pen=pg.mkPen(RED, style=Qt.DashLine)))
            self.p_f.setTitle(f"Espectro de{'' if que.startswith('l ') else ' '}{que} · pico (cadencia) en {pk:.2f} Hz")
            self.p_f.setLabel("bottom", "frecuencia de modulación (Hz)")
            self.result = (t, v, fs, lab)
        sm = C.summary(x, fs, off, 0.0)
        self.res.setText(
            f"<b>{sm.tipo}</b> · portadora {sm.portadora_hz / 1e6:.6f} MHz · ancho −3 dB {sm.bw3_hz / 1e3:.2f} kHz · "
            f"−20 dB {sm.bw20_hz / 1e3:.2f} kHz · 99 % {sm.bw99_hz / 1e3:.2f} kHz · profundidad AM "
            f"{sm.am_profundidad:.2f} · desviación FM {sm.fm_desviacion_hz / 1e3:.2f} kHz"
            + (f" · cadencia {sm.cadencia_hz:.2f} Hz" if sm.cadencia_hz else "")
            + f" · tramo de {x.size} muestras a {fs / 1e6:.6g} MHz")

    def histogram(self):
        if self.result is None:
            return
        _t, v, _fs, lab = self.result
        y, e = np.histogram(np.asarray(v)[np.isfinite(v)], 100)
        self.p_f.clear()
        self.p_f.plot(e, y, stepMode="center", fillLevel=0, brush=(80, 120, 200, 120), pen=pg.mkPen(BLUE))
        self.p_f.setTitle(f"Histograma: {lab}")
        self.p_f.setLabel("bottom", lab)

    def extract_cdw(self):
        if self.sig is None:
            return
        from pulpro.gui.cdw_dialogs import CdwExtractDialog, CdwViewer
        d = CdwExtractDialog(self)
        if d.exec() != QtWidgets.QDialog.Accepted or d.result is None:
            return
        r = d.result
        self.main.log(f"NG-CDW: {len(r)} eventos de {os.path.basename(self.sig.path)} en {d.path_out} "
                      f"({r.info.get('formas', '')}; {r.info.get('D')} muestras por punto)")
        v = CdwViewer(self.main, self.main, cdw=r)
        base = re.sub(r"\.(sigmf-data|sigmf-meta|wav|cnt)$", "", self.sig.path, flags=re.I)
        if os.path.isfile(base + "_verdad.ngcdw"):                 # simulación: se compara con la verdad
            from pulpro.analysis.cdw import compare
            from pulpro.io.ngcdw import read_ngcdw
            m = compare(r, read_ngcdw(base + "_verdad.ngcdw"))
            v.res.setText(f"Frente a la verdad de simulación: {m.text()}")
            self.main.log(f"NG-CDW frente a la verdad de simulación: {m.text()}")
        v.show()

    def save_selection(self):
        if self.sig is None:
            return
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar el tramo", self.main._dir(),
                                                     "SigMF (*.sigmf-data);;WAV (*.wav);;SITRADISER (*.cnt)")
        if not p:
            return
        _i0, x = self._selection()
        s = self.sig
        try:
            w = ContinuousWriter(p, x.size, s.fs, self.rf.value() * 1e6, self.fi.value() * 1e6,
                                 complex_=np.iscomplexobj(x), full_scale=float(np.max(np.abs(x))) * 1.12 or 1.0,
                                 description=f"Tramo de {os.path.basename(s.path)}")
            w.write(x)
            w.close()
        except Exception as e:  # noqa: BLE001
            error_box(self, "Guardar", e)
            return
        self.main.log(f"Tramo de onda continua guardado en {w.path}")


class CwSimDialog(QtWidgets.QDialog):
    """Simulador de onda continua (appsimcw)."""

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.setWindowTitle("PULPRO · Simulador de onda continua")
        f = QtWidgets.QFormLayout(self)
        c = CwCfg()
        self.fs = spin(0.001, 1e5, c.fs_hz / 1e6, 6, 1, " MHz")
        self.dur = spin(1e-6, 1e6, c.duracion_s, 6, 0.1, " s")
        self.dur.setToolTip("Se genera por bloques: la duración no está limitada por la memoria")
        self.rf = spin(0, 1e6, c.rf_hz / 1e6, 6, 1, " MHz")
        self.pc = spin(-1e5, 1e5, c.portadora_hz / 1e3, 3, 10, " kHz")
        self.out = QtWidgets.QComboBox()
        self.out.addItem("I/Q compleja (portadora respecto al centro)", "iq")
        self.out.addItem("Real en FI, como el .cnt de SITRADISER (portadora = FI)", "fi")
        self.bb = QtWidgets.QComboBox()
        for k, t in BB.items():
            self.bb.addItem(t, k)
        self.fbb = spin(0, 1e8, c.f_bb_hz, 3, 100, " Hz")
        self.niv = QtWidgets.QSpinBox()
        self.niv.setRange(1, 64)
        self.niv.setValue(c.niveles)
        self.mod = QtWidgets.QComboBox()
        for k, t in MODS.items():
            self.mod.addItem(t, k)
        self.mod.setCurrentIndex(self.mod.findData(c.mod))
        self.idx = spin(0, 1e9, c.indice, 4, 1000)
        self.idx.setToolTip("AM: índice 0–1 · FM: desviación de pico en Hz · PM: desviación de fase en rad")
        self.snr = spin(-50, 200, c.snr_db, 1, 1, " dB")
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2 ** 31 - 1)
        self.seed.setValue(1)
        ph = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit(os.path.join(self.main._dir(), "onda_continua.sigmf-data"))
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self.choose)
        ph.addWidget(self.path, 1)
        ph.addWidget(b)
        for lab, w in (("Muestreo:", self.fs), ("Duración:", self.dur), ("RF de la portadora:", self.rf),
                       ("Portadora en la señal:", self.pc), ("Salida:", self.out), ("Moduladora:", self.bb),
                       ("Frecuencia moduladora:", self.fbb), ("Niveles (multinivel):", self.niv),
                       ("Modulación:", self.mod), ("Índice / desviación:", self.idx), ("SNR:", self.snr),
                       ("Semilla:", self.seed), ("Fichero (.sigmf-data, .wav, .cnt):", ph)):
            f.addRow(lab, w)
        self.info = QtWidgets.QLabel("FM con rampa o triángulo = FMCW; multinivel con FM = FSK; multinivel de 2 "
                                     "niveles con PM y desviación 2π = BPSK.")
        self.info.setWordWrap(True)
        self.info.setStyleSheet("color: #555;")
        f.addRow(self.info)
        self.truth = QtWidgets.QCheckBox("Grabar la verdad NG-CDW (<raíz>_verdad.ngcdw)")
        self.truth.setToolTip("Un evento exacto por chirp o escalón (FM con tono, rampa, triángulo o multinivel), "
                              "para comprobar la extracción NG-CDW")
        self.truth.setChecked(True)
        f.addRow("", self.truth)
        for w in (self.mod, self.bb):
            w.currentIndexChanged.connect(self._truth_ok)
        self._truth_ok()
        self.open_after = QtWidgets.QCheckBox("Abrir en el análisis de onda continua al terminar")
        self.open_after.setChecked(True)
        f.addRow("", self.open_after)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Simular")
        bb.accepted.connect(self.run)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def _truth_ok(self):
        self.truth.setEnabled(has_cdw_truth(CwCfg(mod=self.mod.currentData(), bb=self.bb.currentData())))

    def choose(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Fichero", self.path.text(),
                                                     "SigMF (*.sigmf-data);;WAV (*.wav);;SITRADISER (*.cnt)")
        if p:
            self.path.setText(p)

    def cfg(self) -> CwCfg:
        return CwCfg(self.fs.value() * 1e6, self.dur.value(), self.rf.value() * 1e6, self.pc.value() * 1e3,
                     self.out.currentData(), self.bb.currentData(), self.fbb.value(), self.niv.value(),
                     self.mod.currentData(), self.idx.value(), self.snr.value(), self.seed.value())

    def run(self):
        c = self.cfg()
        err = c.validate()
        if err:
            error_box(self, "Simulador de onda continua", "\n".join(err))
            return
        prog = QtWidgets.QProgressDialog("Simulando…", "Abortar", 0, 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)

        def cb(frac):
            prog.setValue(int(frac * 1000))
            QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()

        try:
            r = simulate(c, self.path.text(), cb, truth=self.truth.isEnabled() and self.truth.isChecked())
        except Exception as e:  # noqa: BLE001
            prog.close()
            error_box(self, "Simulador de onda continua", e)
            return
        prog.close()
        self.main.log(f"Onda continua simulada: {r['fichero']} ({r['muestras']} muestras, {r['segundos']:.4g} s)"
                      + (f"; verdad NG-CDW: {r['verdad']} ({r['eventos_verdad']} eventos)" if r.get("verdad") else ""))
        self.accept()
        if self.open_after.isChecked():
            CwDialog(self.main, self.main, r["fichero"]).show()
