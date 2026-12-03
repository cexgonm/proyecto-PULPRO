"""Ventanas NG-CDW: extracción de descriptores desde una grabación continua y visor de ficheros NG-CDW."""
from __future__ import annotations

import datetime as dt
import os

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from pulpro.analysis import cdw as X
from pulpro.gui.ecm_dialogs import BLUE, ORANGE, RED, spin
from pulpro.gui.widgets import error_box
from pulpro.io.ngcdw import (CDW_EXT, CDW_FILTER, LABELS, SUBMODS, WAVEFORMS, CDWSet, read_ngcdw, signal_path,
                             to_csv, write_ngcdw)

PLOT_PARAMS = ("dur_ns", "slope", "bw", "f_start", "f_stop", "bri_ns", "pa_dbm", "snr_db", "slope_dev", "phase0",
               "phase_noise", "coherence", "c2c", "similarity")
TABLE_COLS = ("toa_ns", "burst_id", "chirp_id", "dur_ns", "f_start", "f_stop", "bw", "slope", "slope_dev",
              "waveform", "bri_ns", "pa_dbm", "snr_db", "phase0", "phase_noise", "coherence", "c2c")


def signal_t0_ns(sig) -> int:
    """Instante UTC (ns) de la primera muestra si la grabación lo trae (SigMF core:datetime); si no, 0."""
    try:
        cap = (sig.meta.get("captures") or [{}])[0]
        s = cap.get("core:datetime") or sig.meta.get("global", {}).get("core:datetime")
        if s:
            d = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
            if d.tzinfo is None:
                d = d.replace(tzinfo=dt.timezone.utc)
            return int(d.timestamp() * 1e9)
    except (AttributeError, ValueError, TypeError):
        pass
    return 0


def _plot(title, xl, yl):
    p = pg.PlotWidget(title=title)
    p.setBackground("w")
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel("bottom", xl)
    p.setLabel("left", yl)
    return p


# =========================================================================== extracción
class CdwExtractDialog(QtWidgets.QDialog):
    """Opciones de la extracción NG-CDW de una grabación abierta en el análisis CW."""

    def __init__(self, cw, parent=None):
        super().__init__(parent or cw)
        self.cw = cw
        self.result: CDWSet | None = None
        self.path_out = ""
        self.setWindowTitle("PULPRO · Extraer descriptores NG-CDW")
        f = QtWidgets.QFormLayout(self)
        s = cw.sig
        self.scope = QtWidgets.QComboBox()
        self.scope.addItem(f"Tramo seleccionado ({cw.t0.value():.6g} s + {cw.dur.value():.6g} s)", "tramo")
        self.scope.addItem(f"Grabación completa ({s.duration:.6g} s)", "todo")
        self.prof = QtWidgets.QComboBox()
        self.prof.addItem("C: tiempo, frecuencia, fase, saltos de fase, ley de frecuencia y huella", "C")
        self.prof.addItem("B: tiempo y frecuencia (CDW_TEMP + CDW_FREQ_MOD)", "B")
        self.law = QtWidgets.QSpinBox()
        self.law.setRange(0, 4096)
        self.law.setValue(32)
        self.law.setToolTip("Puntos de la ley de frecuencia instantánea (CDW_IF_LAW) por evento; 0 = no se graba")
        self.decim = QtWidgets.QSpinBox()
        self.decim.setRange(0, 1 << 16)
        self.decim.setSpecialValueText("automático")
        self.decim.setToolTip("Muestras promediadas por punto de la ley de frecuencia. Automático: ~400 puntos por "
                              "periodo de la modulación, más si hay ruido")
        self.win = spin(0, 1e6, 0, 3, 0.1, " ms")
        self.win.setSpecialValueText("automática")
        self.win.setToolTip("Duración de cada evento cuando la señal no tiene chirps (CW, AM, BPSK…)")
        self.thr = spin(0.01, 0.99, 0.3, 2, 0.05)
        self.thr.setToolTip("Hay señal si la amplitud supera esta fracción del percentil 95 (separa los burst)")
        base = os.path.splitext(s.path)[0]
        base = base[:-6] if base.lower().endswith(".sigmf") else base
        ph = QtWidgets.QHBoxLayout()
        self.out = QtWidgets.QLineEdit(base + CDW_EXT)
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self.choose)
        ph.addWidget(self.out, 1)
        ph.addWidget(b)
        for lab, w in (("Alcance:", self.scope), ("Perfil:", self.prof), ("Ley de frecuencia:", self.law),
                       ("Muestras por punto:", self.decim), ("Ventana sin chirps:", self.win),
                       ("Umbral de señal:", self.thr), ("Fichero NG-CDW:", ph)):
            f.addRow(lab, w)
        info = QtWidgets.QLabel("Un evento por chirp (rampa, triángulo, senoide, escalón) o por ventana si no hay "
                                "chirps. Frecuencias en RF con la RF y la FI de la ventana de análisis.")
        info.setWordWrap(True)
        info.setStyleSheet("color: #555;")
        f.addRow(info)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Extraer")
        bb.accepted.connect(self.run)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def choose(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Fichero NG-CDW", self.out.text(), CDW_FILTER)
        if p:
            self.out.setText(p)

    def run(self):
        cw, s = self.cw, self.cw.sig
        if self.scope.currentData() == "tramo":
            i0 = int(cw.t0.value() * s.fs)
            i1 = min(s.n, i0 + max(16, int(cw.dur.value() * s.fs)))
        else:
            i0, i1 = 0, s.n
        cfg = X.CdwCfg(decim=self.decim.value(), ventana_s=self.win.value() / 1e3, if_law_pts=self.law.value(),
                       umbral_rel=self.thr.value())
        prog = QtWidgets.QProgressDialog("Extrayendo descriptores NG-CDW…", "Detener", 0, 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(300)

        def cb(frac):
            prog.setValue(int(frac * 1000))
            QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()

        try:
            r = X.extract(s, i0, i1, cfg, rf=cw.rf.value() * 1e6, if_=cw.fi.value() * 1e6, t0_ns=signal_t0_ns(s),
                          progress=cb, profile=self.prof.currentData())
            prog.close()
            if len(r) == 0:
                raise ValueError("No se ha encontrado ningún evento completo en el tramo")
            r.meta["signal_file"] = os.path.basename(s.path)
            self.path_out = write_ngcdw(self.out.text(), r, self.prof.currentData())
        except Exception as e:  # noqa: BLE001
            prog.close()
            error_box(self, "NG-CDW", e)
            return
        r.source = os.path.abspath(self.path_out)
        self.result = r
        self.accept()


# =============================================================================== visor
class _Model(QtCore.QAbstractTableModel):
    def __init__(self, cdw: CDWSet):
        super().__init__()
        self.cdw = cdw
        self.cols = [c for c in TABLE_COLS if c in cdw.data and not (cdw.data[c].dtype.kind == "f"
                                                                     and np.all(np.isnan(cdw.data[c])))]

    def rowCount(self, parent=QtCore.QModelIndex()):
        return len(self.cdw)

    def columnCount(self, parent=QtCore.QModelIndex()):
        return len(self.cols)

    def headerData(self, k, orient, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        if orient != Qt.Horizontal:
            return str(k + 1)
        return "TOA (s)" if self.cols[k] == "toa_ns" else LABELS[self.cols[k]]

    def data(self, idx, role=Qt.DisplayRole):
        if role != Qt.DisplayRole:
            return None
        c = self.cols[idx.column()]
        v = self.cdw.data[c][idx.row()]
        if c == "waveform":
            return WAVEFORMS.get(int(v), "—")
        if c == "toa_ns":
            return f"{self.cdw.t_s()[idx.row()]:.9f} s"
        if isinstance(v, (float, np.floating)):
            return "" if not np.isfinite(v) else f"{v:.6g}"
        return str(v)


class CdwViewer(QtWidgets.QDialog):
    """Visor de un fichero NG-CDW: ley tiempo-frecuencia de los chirps, parámetros y tabla de eventos."""

    def __init__(self, main, parent=None, path: str | None = None, cdw: CDWSet | None = None):
        super().__init__(parent or main)
        self.main = main
        self.cdw: CDWSet | None = None
        self.setWindowTitle("PULPRO · Visor NG-CDW")
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.resize(1250, 900)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        self.lbl = QtWidgets.QLabel("Abra un fichero NG-CDW")
        self.lbl.setWordWrap(True)
        h.addWidget(self.lbl, 1)
        self.buttons = {}
        for name, fn in (("Abrir…", self.choose), ("Abrir la señal", self.open_signal),
                         ("Comparar con…", self.compare), ("Exportar CSV…", self.export_csv)):
            b = QtWidgets.QPushButton(name)
            b.clicked.connect(fn)
            h.addWidget(b)
            self.buttons[name] = b
        v.addLayout(h)
        self.p_tf = _plot("Ley tiempo-frecuencia de los eventos (inicio → fin de cada chirp)", "tiempo (s)", "RF (MHz)")
        v.addWidget(self.p_tf, 3)
        h = QtWidgets.QHBoxLayout()
        self.par = QtWidgets.QComboBox()
        for c in PLOT_PARAMS:
            self.par.addItem(LABELS[c], c)
        self.par.currentIndexChanged.connect(self.plot_param)
        self.hist = QtWidgets.QCheckBox("Histograma")
        self.hist.toggled.connect(self.plot_param)
        h.addWidget(QtWidgets.QLabel("Parámetro:"))
        h.addWidget(self.par)
        h.addWidget(self.hist)
        h.addStretch(1)
        v.addLayout(h)
        self.p_par = _plot("", "tiempo (s)", "")
        v.addWidget(self.p_par, 2)
        self.table = QtWidgets.QTableView()
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        v.addWidget(self.table, 2)
        self.res = QtWidgets.QLabel("")
        self.res.setWordWrap(True)
        self.res.setTextInteractionFlags(Qt.TextSelectableByMouse)
        v.addWidget(self.res)
        self.cursor = pg.InfiniteLine(angle=90, pen=pg.mkPen(RED, style=Qt.DashLine))
        self.cursor2 = pg.InfiniteLine(angle=90, pen=pg.mkPen(RED, style=Qt.DashLine))
        if cdw is not None:
            self.show_cdw(cdw)
        elif path:
            self.load(path)

    # ------------------------------------------------------------------ fichero
    def choose(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Fichero NG-CDW", self.main._dir(), CDW_FILTER)
        if p:
            self.load(p)

    def load(self, path: str):
        try:
            c = read_ngcdw(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "NG-CDW", e)
            return
        self.main._remember(path)
        self.show_cdw(c)

    def show_cdw(self, c: CDWSet):
        self.cdw = c
        name = os.path.basename(c.source) if c.source else "(sin grabar)"
        sig = signal_path(c)
        extra = [f"perfil {c.info['perfiles']}" if c.info.get("perfiles") else "",
                 f"señal: {os.path.basename(sig)}" if sig else ("señal: " + str(c.meta["signal_file"]) + " (no encontrada)"
                                                                if c.meta.get("signal_file") else ""),
                 "CRC erróneo en " + str(c.info["mensajes_crc_erroneo"]) + " mensajes"
                 if c.info.get("mensajes_crc_erroneo") else ""]
        self.lbl.setText(f"<b>{name}</b> · {c.describe()}" + "".join(f" · {e}" for e in extra if e))
        self.buttons["Abrir la señal"].setEnabled(sig is not None)
        self.setWindowTitle(f"PULPRO · Visor NG-CDW — {name}")
        self.model = _Model(c)
        self.table.setModel(self.model)
        self.table.selectionModel().currentRowChanged.connect(self._row)
        self.table.resizeColumnsToContents()
        self.plot_tf()
        self.plot_param()

    # ------------------------------------------------------------------ gráficas
    def plot_tf(self):
        c = self.cdw
        self.p_tf.clear()
        t = c.t_s()
        d = c.data
        te = t + d["dur_ns"] / 1e9
        law = [i for i, e in enumerate(c.extra) if e.get("if_law") is not None]
        x = np.empty(2 * len(c))
        y = np.empty(2 * len(c))
        x[0::2], x[1::2], y[0::2], y[1::2] = t, te, d["f_start"], d["f_stop"]
        self.p_tf.plot(x, y, pen=pg.mkPen(BLUE, width=2), connect="pairs")
        if law and len(law) <= 20000:
            xs, ys = [], []
            for i in law:
                dt_ns, f = c.extra[i]["if_law"]
                xs.append(t[i] + np.arange(f.size) * dt_ns / 1e9)
                ys.append(f)
                xs.append([np.nan])
                ys.append([np.nan])
            self.p_tf.plot(np.concatenate(xs), np.concatenate(ys), pen=pg.mkPen(ORANGE), connect="finite")
            self.p_tf.setTitle("Ley tiempo-frecuencia: inicio → fin de cada evento (azul) y ley medida "
                               "CDW_IF_LAW (naranja)")
        steps = [(t[i], te[i], e["steps"]) for i, e in enumerate(c.extra) if e.get("steps") is not None]
        if steps and len(steps) < 5000:
            for a, b, fs in steps:
                for f in fs:
                    self.p_tf.plot([a, b], [f, f], pen=pg.mkPen(ORANGE, width=1))
        jumps = [(t[i] + e["jumps"]["t"] / 1e9) for i, e in enumerate(c.extra) if e.get("jumps") is not None
                 and len(e["jumps"])]
        if jumps:
            tj = np.concatenate(jumps)[:200000]
            fj = np.interp(tj, t, d["f_start"])
            self.p_tf.plot(tj, fj, pen=None, symbol="t", symbolSize=6, symbolBrush=RED)
            self.p_tf.setTitle("Ley tiempo-frecuencia; triángulos rojos: saltos de fase (CDW_PHASE_JUMPS)")
        self.p_tf.addItem(self.cursor)

    def plot_param(self):
        if self.cdw is None:
            return
        c = self.cdw
        k = self.par.currentData()
        y = np.asarray(c.data[k], float)
        self.p_par.clear()
        ok = np.isfinite(y)
        if not ok.any():
            self.p_par.setTitle(f"{LABELS[k]}: no viene en el fichero (perfil B o no medido)")
            return
        if self.hist.isChecked():
            h, e = np.histogram(y[ok], 100)
            self.p_par.plot(e, h, stepMode="center", fillLevel=0, brush=(80, 120, 200, 120), pen=pg.mkPen(BLUE))
            self.p_par.setLabel("bottom", LABELS[k])
            self.p_par.setLabel("left", "eventos")
        else:
            self.p_par.plot(c.t_s()[ok], y[ok], pen=None, symbol="o", symbolSize=4, symbolBrush=BLUE)
            self.p_par.setLabel("bottom", "tiempo (s)")
            self.p_par.setLabel("left", LABELS[k])
            self.p_par.addItem(self.cursor2)
        self.p_par.setTitle(f"{LABELS[k]} · mediana {np.median(y[ok]):.6g} · desviación típica {np.std(y[ok]):.3g}")

    def _row(self, cur, _prev):
        if self.cdw is None or not cur.isValid():
            return
        i = cur.row()
        t = float(self.cdw.t_s()[i])
        self.cursor.setValue(t)
        self.cursor2.setValue(t)
        d = self.cdw.data
        e = self.cdw.extra[i]
        txt = (f"Evento {i + 1}: {WAVEFORMS.get(int(d['waveform'][i]), '—')}"
               + (f" · submodulación {SUBMODS.get(int(d['submod'][i]), d['submod'][i])}" if d["submod"][i] > 0 else "")
               + f" · burst {d['burst_id'][i]}, chirp {d['chirp_id'][i]} · {d['f_start'][i]:.6f} → {d['f_stop'][i]:.6f} MHz"
               f" en {d['dur_ns'][i] / 1e3:.3f} µs")
        if e.get("jumps") is not None:
            txt += f" · {len(e['jumps'])} saltos de fase"
        if e.get("hash") is not None:
            txt += f" · huella {bytes(e['hash'])[:6].hex()}…"
        self.res.setText(txt)

    # ------------------------------------------------------------------ acciones
    def _current(self) -> int:
        idx = self.table.selectionModel().currentIndex() if self.table.selectionModel() else None
        return idx.row() if idx is not None and idx.isValid() else 0

    def open_signal(self):
        if self.cdw is None:
            return
        p = signal_path(self.cdw)
        if not p:
            error_box(self, "NG-CDW", "No se encuentra la grabación de la que salen los eventos "
                                      f"({self.cdw.meta.get('signal_file') or 'sin SESSION_METADATA.signal_file'})")
            return
        from pulpro.gui.cw_dialogs import CwDialog
        i = self._current()
        d = self.cdw.data
        dur = float(d["dur_ns"][i]) / 1e9
        w = CwDialog(self.main, self.main, p)
        if w.sig is None:
            return
        w.t0.setValue(max(0.0, float(self.cdw.t_s()[i]) - dur))
        w.dur.setValue(3 * dur)
        w._spins_changed()
        w.op.setCurrentIndex(2)                          # frecuencia instantánea
        w.process()
        w.show()

    def compare(self):
        if self.cdw is None:
            return
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "NG-CDW de referencia (p. ej. la verdad del simulador)",
                                                     self.main._dir(), CDW_FILTER)
        if not p:
            return
        try:
            ref = read_ngcdw(p)
        except Exception as e:  # noqa: BLE001
            error_box(self, "NG-CDW", e)
            return
        m = X.compare(self.cdw, ref)
        self.res.setText(f"Comparación con {os.path.basename(p)}: {m.text()}")
        self.main.log(f"NG-CDW {os.path.basename(self.cdw.source)} frente a {os.path.basename(p)}: {m.text()}")

    def export_csv(self):
        if self.cdw is None:
            return
        base = os.path.splitext(self.cdw.source)[0] if self.cdw.source else os.path.join(self.main._dir(), "ngcdw")
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar CSV", base + ".csv", "CSV (*.csv)")
        if p:
            to_csv(self.cdw, p)
            self.main.log(f"Eventos NG-CDW exportados a {p}")
