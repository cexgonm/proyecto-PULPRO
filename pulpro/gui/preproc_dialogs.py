"""Menú Preprocesado: como en SITRADISER, los cargadores y el preprocesado de capturas.

* Señal digitalizada (LeCroy, Tektronix, PDA, Tektronix PARDO): extrae los PDW de la
  envolvente AM y la FM (apppreprocesado, PrepLcry, prep_tek, preppda) y genera el índice
  .mcm o un NG-PDW con la señal I/Q y AM de los segmentos.
* Ficheros de pulsos INDRA (SCAN/SCATER .nscan .pscan, Aldebarán .ald, alertadores ALR-400
  sin extensión): se reconocen por el contenido (Prepscan, PrepAldeba, PrepScater).
* Muestras intrapulso INDRA (clase 2): un pulso por fichero (scater_intra_prep).
* Exportación de pulsos a CSV.
"""
from __future__ import annotations

import os

import numpy as np
import pyqtgraph as pg
from PySide6 import QtWidgets
from PySide6.QtCore import Qt

from pulpro.analysis import intra as IN
from pulpro.analysis.preproc import (PrepParams, am_estpw, noise_level, preprocess, preprocess_continuous, to_pdwset,
                                     _am_scale)
from pulpro.gui.ecm_dialogs import BLUE, ORANGE, RED, spin
from pulpro.gui.widgets import ask_signal_mode, error_box
from pulpro.io.csvexport import write_csv
from pulpro.io.formats import write_pulses
from pulpro.io.signal import SIGNAL_EXTS, SignalError, SignalFile

INDRA_FILTER = ("Pulsos INDRA: SCAN, SCATER, Aldebarán (*.nscan *.pscan *.ald *.scater *.inter_scater "
                "*.inter_gesta elint-*);;Sin extensión, p. ej. alertadores ALR-400 (*);;Todos (*)")
INTRA_FILTER = ("Muestras intrapulso INDRA (*.scater *.intra_scater *.intra_gesta *.ip2 *.pscan *.nscan);;"
                "Todos (*)")


def _plot(title, xl="µs", yl=""):
    p = pg.PlotWidget(title=title)
    p.setBackground("w")
    p.showGrid(x=True, y=True, alpha=0.3)
    p.setLabel("bottom", xl)
    if yl:
        p.setLabel("left", yl)
    return p


# ======================================================================== CSV
class CsvDialog(QtWidgets.QDialog):
    """Qué pulsos exportar y con qué formato numérico."""

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.setWindowTitle("PULPRO · Exportar pulsos a CSV")
        f = QtWidgets.QFormLayout(self)
        self.scope = QtWidgets.QComboBox()
        ws = main.prj.ws
        self._scopes = []
        if main.selection.size:
            self._scopes.append((f"Selección ({main.selection.size} pulsos)", main.selection))
        cur = ws.current
        if cur is not None:
            idx = ws.indices(cur.id)
            self._scopes.append((f"Capa actual «{cur.name}» ({idx.size} pulsos)", idx))
        raw = ws.indices(ws.RAW_ID)
        self._scopes.append((f"Toda la captura ({raw.size} pulsos)", raw))
        for t, _ in self._scopes:
            self.scope.addItem(t)
        f.addRow("Pulsos:", self.scope)
        self.variant = QtWidgets.QComboBox()
        self.variant.addItem("Excel en español (separador ; y coma decimal)", "es")
        self.variant.addItem("Estándar (separador , y punto decimal)", "std")
        last = main.settings.value("csv_variante", "es")
        self.variant.setCurrentIndex(max(0, self.variant.findData(last)))
        f.addRow("Formato:", self.variant)
        self.hdr = QtWidgets.QCheckBox("Escribir también la cabecera del fichero original (_cabecera.txt)")
        self.hdr.setChecked(True)
        f.addRow("", self.hdr)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.accept)
        bb.rejected.connect(self.reject)
        f.addRow(bb)

    def run(self):
        if self.exec() != QtWidgets.QDialog.Accepted:
            return
        idx = self._scopes[self.scope.currentIndex()][1]
        src = self.main.prj.pdw.source
        base = os.path.splitext(os.path.basename(src))[0] if src and src != "sintético" else "pulsos"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self.main, "Exportar a CSV",
                                                        os.path.join(self.main._dir(), base + ".csv"),
                                                        "CSV (*.csv)")
        if not path:
            return
        try:
            path = write_csv(path, self.main.prj.pdw, idx, self.variant.currentData(), self.hdr.isChecked())
        except Exception as e:  # noqa: BLE001
            error_box(self.main, "Exportar a CSV", e)
            return
        self.main.settings.setValue("csv_variante", self.variant.currentData())
        self.main.log(f"Exportados {idx.size} pulsos a {path}")


# ============================================================ PREPROCESADO
class PreprocDialog(QtWidgets.QDialog):
    """Preprocesado automático de una captura segmentada AM/FM: señal → PDW."""

    KEYS = ("fm", "suav", "unir", "espureo", "umbral")

    def __init__(self, main, parent=None, path: str | None = None):
        super().__init__(parent or main)
        self.main = main
        self.sig: SignalFile | None = None
        self.pdw = None
        self.params = None
        self.setWindowTitle("PULPRO · Preprocesado de señal digitalizada")
        self.resize(1150, 760)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        self.path = QtWidgets.QLineEdit()
        self.path.setReadOnly(True)
        self.path.setPlaceholderText("Fichero AM (.lam, .ama, .afm, .tam) o cualquier canal de la captura")
        b = QtWidgets.QPushButton("Abrir captura…")
        b.clicked.connect(self.choose)
        self.b_info = QtWidgets.QPushButton("Información adicional…")
        self.b_info.setToolTip("Cabecera de la captura: fecha, hora, canales, escala, sintonía, GPS, dispositivo…")
        self.b_info.clicked.connect(self.show_info)
        self.b_info.setEnabled(False)
        h.addWidget(self.path, 1)
        h.addWidget(b)
        h.addWidget(self.b_info)
        v.addLayout(h)
        self.desc = QtWidgets.QLabel("")
        self.desc.setWordWrap(True)
        v.addWidget(self.desc)
        body = QtWidgets.QHBoxLayout()
        v.addLayout(body, 1)
        # ---- parámetros
        g = QtWidgets.QGroupBox("Parámetros (como los deslizadores de SITRADISER)")
        f = QtWidgets.QFormLayout(g)
        st = main.settings
        val = lambda k, d: float(st.value(f"prep_{k}", d))
        self.fm = spin(0, 10000, val("fm", 0), 1, 10, " MHz")
        self.fm.setSpecialValueText("la de la captura")
        self.fm.setToolTip("Frecuencia de trabajo: se diezma tomando 1 de cada D muestras (0 = sin diezmar)")
        self.suav = spin(0, 100, val("suav", 0), 3, 0.05, " µs")
        self.suav.setToolTip("Suavizado de la envolvente (media móvil)")
        self.unir = spin(0, 1000, val("unir", 0.1), 3, 0.1, " µs")
        self.unir.setToolTip("Une dos detecciones separadas como mucho este tiempo (pulsos rotos por el ruido)")
        self.espureo = spin(0, 100, val("espureo", 0), 3, 0.05, " µs")
        self.espureo.setToolTip("Descarta detecciones de esta duración o menos")
        self.umbral = spin(0, 10, val("umbral", 0), 4, 0.01)
        self.umbral.setSpecialValueText("automático (70 % del máx.)")
        self.umbral_db = spin(0, 60, 12, 1, 1, " dB")
        self.umbral_db.setToolTip("Grabación continua: umbral automático sobre el nivel de ruido de la envolvente")
        self.umbral_db.setEnabled(False)
        self.noise = 0.0
        self.blanq = QtWidgets.QCheckBox("Blanqueo (envolvente al cuadrado)")
        self.seg_ini = QtWidgets.QSpinBox()
        self.seg_ini.setRange(1, 10 ** 7)
        self.seg_num = QtWidgets.QSpinBox()
        self.seg_num.setRange(0, 10 ** 7)
        self.seg_num.setSpecialValueText("todos")
        self.seg_paso = QtWidgets.QSpinBox()
        self.seg_paso.setRange(1, 10 ** 6)
        self.c_pf = QtWidgets.QCheckBox("PF desde la FM (RF de sintonía + media de la FM)")
        self.c_pf.setChecked(True)
        self.c_ttc = QtWidgets.QCheckBox("TTC y PBW con el análisis intrapulso (lento)")
        self.trazas = QtWidgets.QCheckBox("Trazas: dibujar cada segmento al preprocesar (lento)")
        self.trazas.setToolTip("Como «Trazas» de SITRADISER: muestra la AM, la envolvente filtrada, el umbral y los\n"
                               "pulsos de cada segmento mientras se preprocesa. Penaliza mucho la velocidad.")
        for lab, w in (("Fm de trabajo:", self.fm), ("Suavizado:", self.suav), ("Unir separaciones ≤", self.unir),
                       ("Suprimir espúreos ≤", self.espureo), ("Umbral:", self.umbral),
                       ("Sobre el ruido (continua):", self.umbral_db), ("", self.blanq),
                       ("Segmento inicial:", self.seg_ini), ("Nº de segmentos:", self.seg_num),
                       ("Paso:", self.seg_paso), ("", self.c_pf), ("", self.c_ttc), ("", self.trazas)):
            f.addRow(lab, w)
        tip = QtWidgets.QLabel("Con las capturas LeCroy de Almería 2017 el .mcm de SITRADISER se reproduce "
                               "exactamente con Fm 50 MHz y unir 5 µs (GHAZAOUETAD) o con la Fm de la captura "
                               "y unir 0,1 µs (finador2935).")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #555;")
        f.addRow(tip)
        body.addWidget(g)
        # ---- vista de segmento
        right = QtWidgets.QVBoxLayout()
        hs = QtWidgets.QHBoxLayout()
        hs.addWidget(QtWidgets.QLabel("Probar en el segmento"))
        self.seg_view = QtWidgets.QSpinBox()
        self.seg_view.setRange(1, 1)
        self.seg_view.valueChanged.connect(self.show_segment)
        hs.addWidget(self.seg_view)
        b = QtWidgets.QPushButton("Probar")
        b.clicked.connect(self.show_segment)
        hs.addWidget(b)
        hs.addSpacing(16)
        hs.addWidget(QtWidgets.QLabel("Señales:"))
        self.show_ch = {}
        for ch in ("AM", "FM", "I/Q"):
            cb = QtWidgets.QCheckBox(ch)
            cb.setChecked(ch != "I/Q")
            cb.toggled.connect(self._toggle_panels)
            hs.addWidget(cb)
            self.show_ch[ch] = cb
        hs.addStretch(1)
        right.addLayout(hs)
        self.p_am = _plot("Envolvente AM, envolvente filtrada, umbral y pulsos detectados", "µs", "V norm.")
        self.p_fm = _plot("FM", "µs", "MHz")
        self.p_fm.setXLink(self.p_am)
        self.p_iq = _plot("I (azul) y Q (naranja)", "µs", "V")
        self.p_iq.setXLink(self.p_am)
        right.addWidget(self.p_am, 3)
        right.addWidget(self.p_fm, 2)
        right.addWidget(self.p_iq, 2)
        self.p_iq.setVisible(False)
        self.seg_lbl = QtWidgets.QLabel("")
        right.addWidget(self.seg_lbl)
        body.addLayout(right, 1)
        # ---- acciones
        self.res = QtWidgets.QLabel("")
        self.res.setWordWrap(True)
        v.addWidget(self.res)
        bb = QtWidgets.QHBoxLayout()
        self.b_run = QtWidgets.QPushButton("Preprocesar")
        self.b_run.clicked.connect(self.run)
        self.b_mcm = QtWidgets.QPushButton("Guardar índice .mcm y abrir…")
        self.b_mcm.clicked.connect(lambda: self.save(".mcm"))
        self.b_ng = QtWidgets.QPushButton("Guardar NG-PDW con la señal y abrir…")
        self.b_ng.setToolTip("Pulsos + segmentos I/Q y AM, dentro del NG-PDW o en un fichero aparte .ngiq")
        self.b_ng.clicked.connect(lambda: self.save(".ngpdw"))
        self.b_csv = QtWidgets.QPushButton("Exportar CSV…")
        self.b_csv.clicked.connect(self.csv)
        self.b_rev = QtWidgets.QPushButton("Revisar en el editor (sin guardar)")
        self.b_rev.setToolTip("Abre el resultado en el editor con todas las herramientas (histogramas, gráficas,\n"
                              "densidad, raster, DFT, ordenación, intrapulso…) sin grabarlo. Esta ventana sigue\n"
                              "abierta para reprocesar o guardar; también se puede guardar desde el editor.")
        self.b_rev.clicked.connect(self.review)
        for b in (self.b_mcm, self.b_ng, self.b_csv, self.b_rev):
            b.setEnabled(False)
        bb.addWidget(self.b_run)
        bb.addWidget(self.b_rev)
        bb.addStretch(1)
        for b in (self.b_mcm, self.b_ng, self.b_csv):
            bb.addWidget(b)
        close = QtWidgets.QPushButton("Cerrar")
        close.clicked.connect(self.reject)
        bb.addWidget(close)
        v.addLayout(bb)
        if path:
            self.load(path)

    # ------------------------------------------------------------------ captura
    def choose(self):
        pats = " ".join("*" + e for e in SIGNAL_EXTS)
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "Captura segmentada", self.main._dir(),
            f"Capturas y grabaciones de receptor ({pats});;Osciloscopio Rohde & Schwarz (*.bin);;"
            f"Grabación continua I/Q o FI (*.wav *.sigmf-meta *.sigmf-data *.cnt *.wv *.iq.tar *.iqw *.iq);;"
            f"NG-PDW con señal (*.ngpdw);;Todos (*)")
        if path:
            self.load(path)

    def load(self, path: str):
        try:
            self.sig = SignalFile(path)
        except (SignalError, OSError, ValueError) as e:
            error_box(self, "Captura", e)
            return
        if not self.sig.has("AM"):
            error_box(self, "Captura", "La captura no tiene canal AM: no se pueden detectar pulsos")
            self.sig = None
            return
        self.main._remember(path)
        self.path.setText(self.sig.path)
        self.desc.setText(self.sig.describe() + (f" · RF {self.sig.RF:g} MHz" if self.sig.RF else ""))
        n = self.sig.channels["AM"].NSeg
        self.seg_view.setRange(1, n)
        self.seg_ini.setMaximum(n)
        cont = self.sig.fmt == "Continua"
        self.c_pf.setEnabled(self.sig.has("FM") or cont)
        self.c_ttc.setEnabled(self.sig.can_iq())
        self.umbral_db.setEnabled(cont)
        for w in (self.seg_ini, self.seg_num, self.seg_paso):
            w.setEnabled(not cont)
        if cont:                                             # envolvente |I + jQ| con ruido: valores de receptor
            self.noise = noise_level(self.sig)
            self.suav.setValue(0.05)
            self.unir.setValue(0.2)
            self.espureo.setValue(0.05)
            self.umbral.setValue(0.0)
            self.desc.setText(self.desc.text() + f" · grabación continua: la envolvente AM es |I + jQ|; ruido "
                              f"{self.noise:.3g} · se procesa entera por bloques solapados")
        self.pdw = None
        for b in (self.b_mcm, self.b_ng, self.b_csv, self.b_rev):
            b.setEnabled(False)
        self.b_info.setEnabled(True)
        has_iq = self.sig.has("I") or cont
        self.show_ch["I/Q"].setEnabled(has_iq)
        self.show_ch["FM"].setEnabled(self.sig.has("FM") or cont)
        if not has_iq:
            self.show_ch["I/Q"].setChecked(False)
        self._toggle_panels()
        self.show_segment()

    def _params(self) -> PrepParams:
        return PrepParams(fm=self.fm.value() or None, suav=self.suav.value(), unir=self.unir.value(),
                          espureo=self.espureo.value(), umbral=self.umbral.value(), blanqueo=self.blanq.isChecked(),
                          seg_ini=self.seg_ini.value(), seg_num=self.seg_num.value() or None,
                          seg_paso=self.seg_paso.value(), calc_pf=self.c_pf.isChecked(),
                          calc_ttc=self.c_ttc.isChecked())

    def _toggle_panels(self, *_):
        for ch, pl in (("AM", self.p_am), ("FM", self.p_fm), ("I/Q", self.p_iq)):
            pl.setVisible(self.show_ch[ch].isChecked() and self.show_ch[ch].isEnabled())

    def show_segment(self):
        if self.sig is None:
            return
        p = self._params()
        k = self.seg_view.value()
        c = self.sig.channels["AM"]
        D = 1 if not p.fm else max(1, int(np.floor(c.Fm / p.fm)))
        fm = c.Fm / D
        am = self.sig.read("AM", k)[::D] * _am_scale(self.sig)
        am[0] = am[-1] = 0.0
        u = p.umbral
        if self.sig.fmt == "Continua" and u <= 0:
            u = self.noise * 10 ** (self.umbral_db.value() / 20)
        mi, mf, pw, env, umb = am_estpw(am, fm, p.suav, p.unir, p.espureo, p.blanqueo, u)
        self._draw(k, am, env, umb, mi, mf, D, fm)

    def _draw(self, k, am, env, umb, mi, mf, D, fm):
        """Dibuja un segmento: AM, envolvente filtrada, umbral y pulsos; FM e I/Q si se piden."""
        c = self.sig.channels["AM"]
        t = np.arange(am.size) / fm
        self.p_am.clear()
        self.p_am.plot(t, am, pen=pg.mkPen(BLUE))
        self.p_am.plot(t, env, pen=pg.mkPen(ORANGE))
        self.p_am.addItem(pg.InfiniteLine(umb, angle=0, pen=pg.mkPen(RED, style=Qt.DashLine)))
        mark = np.full(am.size, np.nan)
        for a, b in zip(mi, mf):
            mark[a - 1:b] = np.max(env)
        self.p_am.plot(t, mark, pen=pg.mkPen("#3cb44b", width=3))
        cont = self.sig.fmt == "Continua"
        self.p_fm.clear()
        if self.p_fm.isVisible() and (self.sig.has("FM") or cont):
            if self.sig.has("FM"):
                fmv = self.sig.read("FM", k)[::D]
            else:                                            # frecuencia instantánea de la I/Q (MHz)
                z = self.sig.baseband((k - 1) * c.LSeg, k * c.LSeg)
                fmv = np.concatenate([[0.0], np.angle(z[1:] * np.conj(z[:-1])) / (2 * np.pi) * c.Fm])[::D]
            fmv = fmv[:am.size]
            self.p_fm.plot(t[:fmv.size], fmv, pen=pg.mkPen("#888"))
            m2 = np.full(fmv.size, np.nan)
            for a, b in zip(mi, mf):
                m2[a - 1:b] = fmv[a - 1:b]
            self.p_fm.plot(t[:fmv.size], m2, pen=pg.mkPen(RED, width=2))
        self.p_iq.clear()
        if self.p_iq.isVisible():
            if cont:
                z = self.sig.baseband((k - 1) * c.LSeg, k * c.LSeg)[::D]
                iv, qv = z.real, z.imag
            else:
                iv = self.sig.read("I", k)[::D] if self.sig.has("I") else None
                qv = self.sig.read("Q", k)[::D] if self.sig.has("Q") else None
            for v, col in ((iv, BLUE), (qv, ORANGE)):
                if v is not None:
                    v = v[:am.size]
                    self.p_iq.plot(t[:v.size], v, pen=pg.mkPen(col))
        te = self.sig.te()[k - 1]
        pw = (np.asarray(mf) - np.asarray(mi) + 1) / fm if len(mi) else np.empty(0)
        self.seg_lbl.setText(f"Segmento {k}: disparo {te:.3f} µs · {len(mi)} pulsos · PW (µs) "
                             + ", ".join(f"{x:.2f}" for x in pw[:8]) + (" …" if pw.size > 8 else "")
                             + f" · umbral {umb:.4f}")

    def show_info(self):
        """«Información adicional»: la cabecera de cada canal de la captura."""
        if self.sig is None:
            return
        rows = [("Fichero", self.sig.path), ("Formato", self.sig.fmt),
                ("Frecuencia de muestreo", f"{self.sig.Fm:g} MHz"), ("Nº de segmentos", str(self.sig.NSeg)),
                ("Longitud de segmento", f"{self.sig.LSeg} muestras"),
                ("Sintonía (RF)", f"{self.sig.RF:g} MHz" if self.sig.RF else "—")]
        for ch, c in self.sig.channels.items():
            rows.append((f"── Canal {ch}", os.path.basename(c.path) if c.fmt != "derived" else "|I + jQ| (calculada)"))
            for key, val in (c.header or {}).items():
                if isinstance(val, np.ndarray):
                    if val.size > 8:
                        continue
                    val = np.array2string(val, precision=6)
                elif isinstance(val, (list, tuple, dict)):
                    if len(val) > 8:
                        continue
                elif isinstance(val, bytes):
                    val = val.decode("latin-1", "replace").strip("\0 ")
                rows.append((f"   {key}", str(val)))
        dlg = QtWidgets.QDialog(self)
        dlg.setWindowTitle("Información adicional de la captura")
        dlg.resize(640, 560)
        lay = QtWidgets.QVBoxLayout(dlg)
        tb = QtWidgets.QTableWidget(len(rows), 2)
        tb.setHorizontalHeaderLabels(["Campo", "Valor"])
        tb.verticalHeader().setVisible(False)
        tb.horizontalHeader().setSectionResizeMode(1, QtWidgets.QHeaderView.Stretch)
        for i, (a, b) in enumerate(rows):
            tb.setItem(i, 0, QtWidgets.QTableWidgetItem(a))
            tb.setItem(i, 1, QtWidgets.QTableWidgetItem(b))
        tb.resizeColumnToContents(0)
        tb.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        lay.addWidget(tb)
        bb = QtWidgets.QDialogButtonBox()
        bb.addButton("Cerrar", QtWidgets.QDialogButtonBox.RejectRole)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        self._info_dlg = dlg
        dlg.show()

    def review(self):
        """Abre el resultado en el editor sin guardarlo (herramientas de SITRADISER antes de grabar)."""
        if self.pdw is None:
            return
        from pulpro.core.project import Project
        prj = Project(self.pdw)
        prj.signal_path = self.sig.path
        self.main.load_project_obj(prj, f"{os.path.basename(self.sig.path)} (preprocesado sin guardar)")
        self.main.log("Preprocesado abierto en el editor sin guardar: use Archivo → Grabar para guardarlo")
        self.main.raise_()
        self.main.activateWindow()

    # --------------------------------------------------------------- proceso
    def run(self):
        if self.sig is None:
            return
        p = self._params()
        for k in self.KEYS:
            self.main.settings.setValue(f"prep_{k}", getattr(self, k).value())
        prog = QtWidgets.QProgressDialog("Preprocesando…", "Abortar", 0, 100, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)

        def progress(j, n):
            prog.setMaximum(max(n, 1))
            prog.setValue(j)
            prog.setLabelText(f"Segmento {j} de {n}")
            QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()

        try:
            if self.sig.fmt == "Continua":
                r = preprocess_continuous(self.sig, p, progress, umbral_db=self.umbral_db.value())
            else:
                c = self.sig.channels["AM"]
                D = 1 if not p.fm else max(1, int(np.floor(c.Fm / p.fm)))

                def traza_fn(k, am, env, umb, mi, mf):        # «Trazas» de SITRADISER
                    self.seg_view.blockSignals(True)
                    self.seg_view.setValue(k)
                    self.seg_view.blockSignals(False)
                    self._draw(k, am, env, umb, mi, mf, D, c.Fm / D)
                    QtWidgets.QApplication.processEvents()
                r = preprocess(self.sig, p, progress, traza=traza_fn if self.trazas.isChecked() else None)
        except Exception as e:  # noqa: BLE001
            prog.close()
            error_box(self, "Preprocesado", e)
            return
        prog.close()
        if not r.toa:
            self.res.setText("No se ha detectado ningún pulso: revise el umbral y los filtros con «Probar».")
            return
        self.pdw = to_pdwset(r, self.sig, params=p)
        self.params = p
        txt = (f"<b>{len(self.pdw)} pulsos</b> en {r.segmentos} segmentos"
               + (" (abortado)" if r.abortado else "")
               + f" · PW mediana {np.median(r.pw):.3f} µs"
               + (f" · PF mediana {np.median(r.pf):.2f} MHz" if r.pf else ""))
        if r.toa_no_monotono:
            txt += f" · <span style='color:#c00'>{r.toa_no_monotono} segmentos con TOA hacia atrás</span>"
        self.res.setText(txt)
        for b in (self.b_mcm, self.b_ng, self.b_csv, self.b_rev):
            b.setEnabled(True)
        self.main.log(f"Preprocesado {os.path.basename(self.sig.path)}: {len(self.pdw)} pulsos")

    def save(self, ext: str):
        if self.pdw is None:
            return
        stem = os.path.splitext(self.sig.path)[0]
        flt = "SITRADISER (*.mcm)" if ext == ".mcm" else "NG-PDW (*.ngpdw)"
        mode = "interno"
        if ext != ".mcm":
            mode = ask_signal_mode(self, self.sig, allow_none=False)
            if not mode:
                return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar", stem + ext, flt)
        if not path:
            return
        try:
            if ext == ".mcm":
                if os.path.dirname(os.path.abspath(path)) != os.path.dirname(self.sig.path):
                    QtWidgets.QMessageBox.information(
                        self, "Índice .mcm", "El .mcm se guarda en otra carpeta que la señal: PULPRO no la "
                        "encontrará sola. Use Análisis → Fichero de señal bruta para asociarla.")
                path = write_pulses(path, self.pdw, fmt=".mcm")
            else:
                path = write_pulses(path, self.pdw, fmt=".ngpdw", signal=self.sig, signal_mode=mode)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Guardar", e)
            return
        self.main.log(f"Preprocesado guardado en {path}")
        self.accept()
        self.main.open_mcm(path)

    def csv(self):
        if self.pdw is None:
            return
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar a CSV",
                                                        os.path.splitext(self.sig.path)[0] + ".csv", "CSV (*.csv)")
        if path:
            variant = self.main.settings.value("csv_variante", "es")
            try:
                path = write_csv(path, self.pdw, variant=variant)
            except Exception as e:  # noqa: BLE001
                error_box(self, "CSV", e)
                return
            self.main.log(f"Exportados {len(self.pdw)} pulsos a {path}")


# ================================================== MUESTRAS INTRAPULSO INDRA
class IndraIntraDialog(QtWidgets.QDialog):
    """Fichero INDRA de muestras intrapulso (clase 2): señal, frecuencia instantánea y clasificación."""

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.setWindowTitle("PULPRO · Muestras intrapulso INDRA")
        self.resize(1000, 700)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        self.lbl = QtWidgets.QLabel("")
        self.lbl.setWordWrap(True)
        b = QtWidgets.QPushButton("Abrir fichero…")
        b.clicked.connect(self.choose)
        h.addWidget(self.lbl, 1)
        h.addWidget(b)
        v.addLayout(h)
        self.p_iq = _plot("I / Q (señal analítica a 0 Hz)", "µs")
        self.p_f = _plot("Frecuencia instantánea", "µs", "MHz")
        self.p_f.setXLink(self.p_iq)
        v.addWidget(self.p_iq, 1)
        v.addWidget(self.p_f, 1)
        self.res = QtWidgets.QLabel("")
        v.addWidget(self.res)

    def choose(self):
        path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Muestras intrapulso INDRA", self.main._dir(),
                                                        INTRA_FILTER)
        if path:
            self.load(path)

    def load(self, path: str):
        from pulpro.io.nscan import read_indra_intra
        try:
            s, fm, info = read_indra_intra(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Muestras intrapulso", e)
            return
        self.main._remember(path)
        t = np.arange(s.size) / fm
        self.p_iq.clear()
        self.p_iq.plot(t, s.real, pen=pg.mkPen(BLUE))
        self.p_iq.plot(t, s.imag, pen=pg.mkPen(ORANGE))
        r = IN.ana_intra(s, fm)
        self.p_f.clear()
        if r.F is not None:
            self.p_f.plot(np.arange(r.F.size) / fm, r.F, pen=pg.mkPen("#888"))
        if r.Ff is not None:
            self.p_f.plot(np.arange(r.Ff.size) / fm, r.Ff, pen=pg.mkPen(RED))
        self.lbl.setText(f"{info['name']} · {info['muestras']} muestras a {info['Fm_MHz']:g} MHz "
                         f"({s.size / fm:.2f} µs tras diezmar ×2) · {info['sensor']}")
        self.res.setText(f"<b>{r.texto}</b> · frecuencia media {r.f_med:.2f} MHz · mín {r.f_min:.2f} · "
                         f"máx {r.f_max:.2f} MHz · ancho {r.ancho:.3f} µs")


# ============================================================ EXPORTAR SEÑAL I/Q
class IqExportDialog(QtWidgets.QDialog):
    """Señal I/Q continua para generadores (genwav, SimuladorAgilent y wav2winIQSim de SITRADISER)."""

    def __init__(self, main, sig, parent=None):
        super().__init__(parent or main)
        from pulpro.io.iqexport import FORMATS
        self.main, self.sig = main, sig
        self.setWindowTitle("PULPRO · Exportar señal I/Q")
        f = QtWidgets.QFormLayout(self)
        f.addRow(QtWidgets.QLabel(sig.describe()))
        self.scope = QtWidgets.QComboBox()
        ws = main.prj.ws
        self._scopes = []
        if main.selection.size:
            self._scopes.append((f"Segmentos de la selección ({main.selection.size} pulsos)", main.selection))
        if ws.current is not None:
            idx = ws.indices(ws.current.id)
            self._scopes.append((f"Segmentos de la capa «{ws.current.name}» ({idx.size} pulsos)", idx))
        self._scopes.append((f"Toda la señal ({sig.NSeg} segmentos)", None))
        for t, _ in self._scopes:
            self.scope.addItem(t)
        f.addRow("Exportar:", self.scope)
        h = QtWidgets.QHBoxLayout()
        self.t0 = spin(0, 1e7, 0, 6, 0.1, " s")
        self.t1 = spin(0, 1e7, 0, 6, 0.1, " s")
        self.t1.setSpecialValueText("hasta el final")
        h.addWidget(self.t0)
        h.addWidget(QtWidgets.QLabel("a"))
        h.addWidget(self.t1)
        f.addRow("Intervalo de TOA:", h)
        self.fmt = QtWidgets.QComboBox()
        for k, t in FORMATS.items():
            self.fmt.addItem(t, k)
        f.addRow("Formato:", self.fmt)
        self.gap = QtWidgets.QComboBox()
        self.gap.addItem("Ceros entre segmentos (como genwav)", "ceros")
        self.gap.addItem("Ruido con el nivel del receptor", "ruido")
        f.addRow("Huecos:", self.gap)
        self.est = QtWidgets.QLabel("")
        self.est.setWordWrap(True)
        f.addRow(self.est)
        b = QtWidgets.QPushButton("Calcular tamaño")
        b.clicked.connect(self.estimate)
        f.addRow("", b)
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.button(QtWidgets.QDialogButtonBox.Ok).setText("Exportar…")
        bb.accepted.connect(self.run)
        bb.rejected.connect(self.reject)
        f.addRow(bb)
        self.estimate()

    def _plan(self):
        from pulpro.io.iqexport import plan
        from pulpro.sim.output import truth_for
        idx = self._scopes[self.scope.currentIndex()][1]
        pdw = self.main.prj.pdw
        if idx is None:
            idx = np.arange(len(pdw))
        t0, t1 = self.t0.value() * 1e6, self.t1.value() * 1e6
        rng = (t0, t1) if t1 > t0 else ((t0, np.inf) if t0 > 0 else None)
        labels = None
        t = truth_for(pdw.source) if pdw.source else None
        if t is not None and t[1].size == len(pdw):
            labels = [t[0]["emisores"][i] for i in t[1][idx]]
        g = lambda k: pdw.get(k)[idx] if pdw.has(k) else None
        return plan(self.sig, pdw.get("toa")[idx], g("pw"), g("pf"), labels, rng)

    def estimate(self):
        try:
            p = self._plan()
        except ValueError as e:
            self.est.setText(str(e))
            return
        self.est.setText(f"{len(p.segments):,} segmentos · {p.n_samples / p.fs_mhz / 1e3:,.3f} ms a "
                         f"{p.fs_mhz:g} MHz · {p.bytes_iq / 1e6:,.1f} MB · {len(p.annotations):,} pulsos".replace(",", "."))

    def run(self):
        from pulpro.io.iqexport import EXT, export_iq
        try:
            p = self._plan()
        except ValueError as e:
            error_box(self, "Exportar señal", e)
            return
        fmt = self.fmt.currentData()
        src = self.main.prj.pdw.source or "senal"
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar señal I/Q",
                                                        os.path.splitext(src)[0] + "_iq" + EXT[fmt], "Todos (*)")
        if not path:
            return
        prog = QtWidgets.QProgressDialog("Exportando…", "Abortar", 0, 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)

        def cb(frac):
            prog.setValue(int(frac * 1000))
            QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()

        try:
            r = export_iq(self.sig, path, fmt, p, self.gap.currentData(),
                          meta={"origen": os.path.basename(src),
                                "inicio_ns": self.main.prj.pdw.info.get("t0_utc_ns", 0)}, progress=cb)
        except Exception as e:  # noqa: BLE001
            prog.close()
            error_box(self, "Exportar señal", e)
            return
        prog.close()
        self.main.log(f"Señal I/Q exportada en {r['fichero']}: {r['muestras']} muestras ({r['duracion_ms']:.3f} ms), "
                      f"{r['segmentos']} segmentos, 32767 = {r['fondo_escala_v']:.4g} V")
        self.accept()
