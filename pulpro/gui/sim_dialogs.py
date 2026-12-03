"""Simulador de escenarios de pulsos (fase 3a): sustituye a SITRADISER/simula (appsim).

Escenarios con varios emisores, modelo de receptor y escritura por bloques en NG-PDW, CSV o
.mcm, con la verdad de qué emisor generó cada pulso. Ver pulpro/sim/engine.py.
"""
from __future__ import annotations

import copy
import os
import re

import numpy as np
from PySide6 import QtCore, QtWidgets
from PySide6.QtCore import Qt

from pulpro.core.pdw import MOP_CODES
from pulpro.gui.widgets import error_box
from pulpro.sim.engine import (PRI_TIPOS, SCAN_TIPOS, VAL_TIPOS, EmitterCfg, PriCfg, ReceiverCfg, Scenario,
                               ScanCfg, ValCfg, validate)
from pulpro.sim.intra import MOP as INTRA_MOP, NEED_BW, NEED_N, SIMETRIAS, TIPOS as INTRA_TIPOS, IntraCfg
from pulpro.sim.output import truth_for
from pulpro.sim.signal import SignalCfg

SCEN_FILTER = "Escenario PULPRO (*.escenario.json *.json)"


def _parse(txt: str) -> list[float]:
    """Lista de números separados por espacios o punto y coma (admite coma decimal)."""
    parts = [p for p in re.split(r"[;\s]+", txt.strip()) if p]
    return [float(p.replace(",", ".")) for p in parts]


def _fmt(v: list[float]) -> str:
    return " ".join(f"{x:g}" for x in v)


def _dspin(lo, hi, val, dec=3, suffix=""):
    s = QtWidgets.QDoubleSpinBox()
    s.setRange(lo, hi)
    s.setDecimals(dec)
    s.setValue(val)
    if suffix:
        s.setSuffix(suffix)
    return s


def demo_emitters() -> list[EmitterCfg]:
    """Escenario de ejemplo: un radar de vigilancia, uno naval con stagger, uno de tiro ágil y uno de seguimiento."""
    return [
        EmitterCfg("Vigilancia S", PriCfg(1, [2500.0], 3), ValCfg(0, [20.0], 1), ValCfg(0, [2950.0], 0.01),
                   ScanCfg(1, [9.36e6], 26e3), -42, 140, mop=3, pbw_mhz=1.0,
                   intra={"tipo": 1, "bw_mhz": 1.0, "n": 13, "simetria": "/"}),
        EmitterCfg("Naval X stagger", PriCfg(8, [450.0, 520.0, 610.0], 0.5), ValCfg(0, [0.8], 2),
                   ValCfg(0, [9410.0], 0.01), ScanCfg(1, [2.52e6], 14e3), -38, 215, mop=2,
                   intra={"tipo": 5, "bw_mhz": 0.0, "n": 13, "simetria": ">"}),
        EmitterCfg("Tiro ágil", PriCfg(0, [180.0]), ValCfg(1, [0.25, 0.5]), ValCfg(2, [9100.0, 9600.0]),
                   ScanCfg(2, [1.0e6, 1.0e6], 60e3), -50, 300),
        EmitterCfg("Seguimiento cónico", PriCfg(6, [300.0], 6, [2e5]), ValCfg(0, [0.4]), ValCfg(0, [15800.0], 0.01),
                   ScanCfg(6, [3.3e4]), -55, 80, mop=1),
    ]


# ====================================================================== emisor
class EmitterDialog(QtWidgets.QDialog):
    def __init__(self, cfg: EmitterCfg, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Emisor · {cfg.nombre}")
        self.cfg = copy.deepcopy(cfg)
        v = QtWidgets.QVBoxLayout(self)
        top = QtWidgets.QFormLayout()
        self.nombre = QtWidgets.QLineEdit(cfg.nombre)
        top.addRow("Nombre:", self.nombre)
        v.addLayout(top)
        grid = QtWidgets.QGridLayout()
        v.addLayout(grid)
        # ---- PRI
        g = QtWidgets.QGroupBox("PRI")
        f = QtWidgets.QFormLayout(g)
        self.pri_t = QtWidgets.QComboBox()
        for k, t in PRI_TIPOS.items():
            self.pri_t.addItem(f"{k} · {t}", k)
        self.pri_t.setCurrentIndex(cfg.pri.tipo)
        self.pri_v = QtWidgets.QLineEdit(_fmt(cfg.pri.pri))
        self.pri_v.setToolTip("Una PRI, o la secuencia para stagger, conmutación aleatoria y dwell (µs)")
        self.pri_var = _dspin(0, 100, cfg.pri.var_pct, 2, " %")
        self.pri_per = QtWidgets.QLineEdit(_fmt(cfg.pri.periodo_us))
        self.pri_per.setToolTip("Periodo de variación (deslizante, vobulada) o duración de cada dwell (µs)")
        self.pri_grp = QtWidgets.QLineEdit(_fmt(cfg.pri.grupo_us))
        self.pri_grp.setToolTip("Desplazamientos de los pulsos del grupo respecto al primero (µs), p. ej. 0 12 30")
        for lab, w in (("Tipo:", self.pri_t), ("PRI (µs):", self.pri_v), ("Variación:", self.pri_var),
                       ("Periodo / dwell (µs):", self.pri_per), ("Grupo (µs):", self.pri_grp)):
            f.addRow(lab, w)
        grid.addWidget(g, 0, 0)
        # ---- PW y PF
        self.vals = {}
        for col, (key, title, unit) in enumerate((("pw", "PW", "µs"), ("pf", "PF", "MHz"))):
            vc: ValCfg = getattr(cfg, key)
            g = QtWidgets.QGroupBox(title)
            f = QtWidgets.QFormLayout(g)
            t = QtWidgets.QComboBox()
            for k, tt in VAL_TIPOS.items():
                t.addItem(f"{k} · {tt}", k)
            t.setCurrentIndex(vc.tipo)
            val = QtWidgets.QLineEdit(_fmt(vc.valores))
            val.setToolTip(f"Valor, secuencia o rango [mín máx] en {unit}")
            tol = _dspin(0, 100, vc.tol_pct, 3, " %")
            f.addRow("Tipo:", t)
            f.addRow(f"Valores ({unit}):", val)
            f.addRow("Tolerancia:", tol)
            self.vals[key] = (t, val, tol)
            grid.addWidget(g, 0, 1 + col)
        # ---- scan
        g = QtWidgets.QGroupBox("Scan de antena")
        f = QtWidgets.QFormLayout(g)
        self.sc_t = QtWidgets.QComboBox()
        for k, t in SCAN_TIPOS.items():
            self.sc_t.addItem(f"{k} · {t}", k)
        self.sc_t.setCurrentIndex(cfg.scan.tipo)
        self.sc_per = QtWidgets.QLineEdit(_fmt([x / 1e6 for x in cfg.scan.periodo_us]))
        self.sc_per.setToolTip("Periodo de scan (s); sectorial: ida y vuelta")
        self.sc_ilu = _dspin(0, 1e7, cfg.scan.iluminacion_us / 1e3, 3, " ms")
        self.sc_ilu.setToolTip("Tiempo que el haz ilumina al receptor en cada pasada")
        self.sc_haz = QtWidgets.QLabel("")
        self.sc_niv = QtWidgets.QSpinBox()
        self.sc_niv.setRange(1, 64)
        self.sc_niv.setValue(cfg.scan.niveles)
        self.sc_tol = _dspin(0, 100, cfg.scan.tol_pct, 2, " %")
        for lab, w in (("Tipo:", self.sc_t), ("Periodo (s):", self.sc_per), ("Iluminación:", self.sc_ilu),
                       ("", self.sc_haz), ("Niveles (raster):", self.sc_niv), ("Tolerancia PA:", self.sc_tol)):
            f.addRow(lab, w)
        for w in (self.sc_per, ):
            w.textChanged.connect(self._beam)
        self.sc_ilu.valueChanged.connect(self._beam)
        self.sc_t.currentIndexChanged.connect(self._beam)
        grid.addWidget(g, 1, 0)
        # ---- resto
        g = QtWidgets.QGroupBox("Señal y distorsión")
        f = QtWidgets.QFormLayout(g)
        self.pa = _dspin(-150, 50, cfg.pa_dbm, 1, " dBm")
        self.aoa = _dspin(0, 360, cfg.aoa_deg, 2, " º")
        self.mop = QtWidgets.QComboBox()
        for k, t in MOP_CODES.items():
            self.mop.addItem(t, k)
        self.mop.setCurrentIndex(max(0, self.mop.findData(cfg.mop)))
        self.pbw = _dspin(0, 10000, cfg.pbw_mhz, 3, " MHz")
        self.t0 = _dspin(0, 1e7, cfg.t0_us / 1e6, 6, " s")
        self.tf = _dspin(0, 1e7, (cfg.t_fin_us or 0) / 1e6, 6, " s")
        self.tf.setSpecialValueText("hasta el final")
        self.esp = _dspin(0, 100, cfg.espureos_pct, 2, " %")
        self.per = _dspin(0, 100, cfg.perdidos_pct, 2, " %")
        for lab, w in (("PA de pico:", self.pa), ("AOA:", self.aoa), ("MOP:", self.mop),
                       ("Ancho de banda intrapulso:", self.pbw), ("Empieza en:", self.t0), ("Termina en:", self.tf),
                       ("Espúreos:", self.esp), ("Pulsos perdidos:", self.per)):
            f.addRow(lab, w)
        grid.addWidget(g, 1, 1)
        g = QtWidgets.QGroupBox("Modulación intrapulso (para la señal I/Q)")
        f = QtWidgets.QFormLayout(g)
        ic = IntraCfg(**cfg.intra)
        self.in_t = QtWidgets.QComboBox()
        for k, t in INTRA_TIPOS.items():
            self.in_t.addItem(f"{k} · {t}", k)
        self.in_t.setCurrentIndex(ic.tipo)
        self.in_bw = _dspin(0, 10000, ic.bw_mhz, 3, " MHz")
        self.in_n = QtWidgets.QSpinBox()
        self.in_n.setRange(1, 64)
        self.in_n.setValue(ic.n)
        self.in_sim = QtWidgets.QComboBox()
        for k, t in SIMETRIAS.items():
            self.in_sim.addItem(f"{k}  {t}", k)
        self.in_sim.setCurrentIndex(max(0, self.in_sim.findData(ic.simetria)))
        for lab, w in (("Tipo:", self.in_t), ("Ancho de banda:", self.in_bw), ("Niveles / orden:", self.in_n),
                       ("Simetría:", self.in_sim)):
            f.addRow(lab, w)
        note = QtWidgets.QLabel("Al cambiar la modulación se ajustan el MOP y el ancho de banda intrapulso del PDW.")
        note.setWordWrap(True)
        note.setStyleSheet("color: #555;")
        f.addRow(note)
        self.in_t.currentIndexChanged.connect(self._intra_changed)
        self.in_bw.valueChanged.connect(self._intra_changed)
        grid.addWidget(g, 1, 2)
        self._intra_enable()
        bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
        bb.accepted.connect(self.ok)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)
        self._beam()

    def _intra_enable(self):
        t = self.in_t.currentData()
        self.in_bw.setEnabled(t in NEED_BW)
        self.in_n.setEnabled(t in NEED_N)
        self.in_sim.setEnabled(t in (1, 2, 3, 5, 7, 8, 9, 10, 11, 12))

    def _intra_changed(self):
        self._intra_enable()
        t = self.in_t.currentData()
        self.mop.setCurrentIndex(max(0, self.mop.findData(INTRA_MOP[t])))
        self.pbw.setValue(self.in_bw.value() if t in NEED_BW else 0.0)

    def _beam(self):
        try:
            per = _parse(self.sc_per.text())
        except ValueError:
            per = []
        t = self.sc_t.currentData()
        if per and t in (1, 3, 5) and per[0] > 0:
            haz = 360 * self.sc_ilu.value() / 1e3 / per[0]
            self.sc_haz.setText(f"≈ {haz:.2f}º de haz ({60 / per[0]:.2f} rpm)")
        else:
            self.sc_haz.setText("")

    def ok(self):
        try:
            c = EmitterCfg(
                nombre=self.nombre.text().strip() or "Emisor",
                pri=PriCfg(self.pri_t.currentData(), _parse(self.pri_v.text()), self.pri_var.value(),
                           _parse(self.pri_per.text()) or [1e6], _parse(self.pri_grp.text()) or [0.0]),
                pw=ValCfg(self.vals["pw"][0].currentData(), _parse(self.vals["pw"][1].text()), self.vals["pw"][2].value()),
                pf=ValCfg(self.vals["pf"][0].currentData(), _parse(self.vals["pf"][1].text()), self.vals["pf"][2].value()),
                scan=ScanCfg(self.sc_t.currentData(), [x * 1e6 for x in _parse(self.sc_per.text())] or [1e6],
                             self.sc_ilu.value() * 1e3, self.sc_niv.value(), self.sc_tol.value()),
                pa_dbm=self.pa.value(), aoa_deg=self.aoa.value(), mop=self.mop.currentData(),
                pbw_mhz=self.pbw.value(), t0_us=self.t0.value() * 1e6,
                t_fin_us=self.tf.value() * 1e6 or None, espureos_pct=self.esp.value(),
                perdidos_pct=self.per.value(), activo=self.cfg.activo,
                intra={"tipo": self.in_t.currentData(), "bw_mhz": self.in_bw.value(), "n": self.in_n.value(),
                       "simetria": self.in_sim.currentData()})
        except ValueError as e:
            error_box(self, "Emisor", f"Hay un número mal escrito: {e}")
            return
        err = validate(c)
        if err:
            error_box(self, "Emisor", "\n".join(err))
            return
        self.cfg = c
        self.accept()


# =================================================================== escenario
class SimDialog(QtWidgets.QDialog):
    COLS = ["", "Nombre", "PRI", "PW (µs)", "PF (MHz)", "Scan", "PA (dBm)", "AOA (º)", "Pulsos/s"]

    def __init__(self, main, parent=None):
        super().__init__(parent or main)
        self.main = main
        self.setWindowTitle("PULPRO · Simulador de escenarios de pulsos")
        self.resize(1150, 760)
        self.sc = Scenario("Escenario", 60.0, 1, "", demo_emitters(), ReceiverCfg(-65, sigma_toa_ns=10,
                                                                                    tiempo_muerto_ns=50))
        v = QtWidgets.QVBoxLayout(self)
        # ---- cabecera
        f = QtWidgets.QHBoxLayout()
        self.nombre = QtWidgets.QLineEdit(self.sc.nombre)
        self.dur = _dspin(0.001, 1e6, self.sc.duracion_s, 3, " s")
        self.dur.setToolTip("Sin límite práctico: la simulación se hace por bloques y la memoria no crece")
        self.seed = QtWidgets.QSpinBox()
        self.seed.setRange(0, 2 ** 31 - 1)
        self.seed.setValue(self.sc.semilla)
        self.fecha_on = QtWidgets.QCheckBox("Fecha de inicio (UTC):")
        self.fecha = QtWidgets.QDateTimeEdit(QtCore.QDateTime.currentDateTimeUtc())
        self.fecha.setDisplayFormat("dd/MM/yyyy HH:mm:ss")
        self.fecha.setTimeSpec(Qt.UTC)
        self.fecha_on.setChecked(True)
        for lab, w in (("Nombre:", self.nombre), ("Duración:", self.dur), ("Semilla:", self.seed)):
            f.addWidget(QtWidgets.QLabel(lab))
            f.addWidget(w)
        f.addWidget(self.fecha_on)
        f.addWidget(self.fecha)
        v.addLayout(f)
        # ---- emisores
        self.table = QtWidgets.QTableWidget(0, len(self.COLS))
        self.table.setHorizontalHeaderLabels(self.COLS)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(2, QtWidgets.QHeaderView.Stretch)
        self.table.cellDoubleClicked.connect(lambda r, c: self.edit())
        self.table.itemChanged.connect(self._toggled)
        v.addWidget(self.table, 1)
        h = QtWidgets.QHBoxLayout()
        for txt, fn in (("Añadir", self.add), ("Editar", self.edit), ("Duplicar", self.dup), ("Quitar", self.remove),
                        ("Ejemplo", self.example)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch(1)
        for txt, fn in (("Cargar escenario…", self.load), ("Guardar escenario…", self.save_sc)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        v.addLayout(h)
        # ---- receptor y salida
        row = QtWidgets.QHBoxLayout()
        g = QtWidgets.QGroupBox("Receptor")
        fr = QtWidgets.QFormLayout(g)
        r = self.sc.receptor
        self.r_sens = _dspin(-200, 50, r.sensibilidad_dbm, 1, " dBm")
        self.r_sat = _dspin(-200, 50, -200, 1, " dBm")
        self.r_sat.setSpecialValueText("sin saturación")
        self.r_fmin = _dspin(0, 1e6, 0, 1, " MHz")
        self.r_fmin.setSpecialValueText("sin límite")
        self.r_fmax = _dspin(0, 1e6, 0, 1, " MHz")
        self.r_fmax.setSpecialValueText("sin límite")
        self.r_res = _dspin(0, 1e6, r.res_toa_ns, 2, " ns")
        self.r_res.setSpecialValueText("sin cuantificar")
        self.r_stoa = _dspin(0, 1e6, r.sigma_toa_ns, 2, " ns")
        self.r_spw = _dspin(0, 1e6, r.sigma_pw_ns, 2, " ns")
        self.r_spf = _dspin(0, 1e4, r.sigma_pf_mhz, 3, " MHz")
        self.r_spa = _dspin(0, 100, r.sigma_pa_db, 2, " dB")
        self.r_saoa = _dspin(0, 180, r.sigma_aoa_deg, 2, " º")
        self.r_dead = _dspin(0, 1e7, r.tiempo_muerto_ns, 1, " ns")
        self.r_sol = QtWidgets.QComboBox()
        self.r_sol.addItem("El pulso más fuerte tapa al más débil", "perder_debil")
        self.r_sol.addItem("Sin solapes (receptor ideal)", "ninguno")
        for lab, w in (("Sensibilidad:", self.r_sens), ("Saturación:", self.r_sat), ("Banda, desde:", self.r_fmin),
                       ("hasta:", self.r_fmax), ("Resolución TOA:", self.r_res), ("σ TOA:", self.r_stoa),
                       ("σ PW:", self.r_spw), ("σ PF:", self.r_spf), ("σ PA:", self.r_spa), ("σ AOA:", self.r_saoa),
                       ("Tiempo muerto:", self.r_dead), ("Solapes:", self.r_sol)):
            fr.addRow(lab, w)
        row.addWidget(g)
        g = QtWidgets.QGroupBox("Salida")
        fo = QtWidgets.QFormLayout(g)
        ph = QtWidgets.QHBoxLayout()
        self.out = QtWidgets.QLineEdit(os.path.join(self.main._dir(), "simulacion"))
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self.choose_out)
        ph.addWidget(self.out, 1)
        ph.addWidget(b)
        fo.addRow("Fichero (sin extensión):", ph)
        self.f_ng = QtWidgets.QCheckBox("NG-PDW")
        self.f_ng.setChecked(True)
        self.f_prof = QtWidgets.QComboBox()
        self.f_prof.addItems(["Perfil B (PDW_CORE + PDW_EXTENDED, 60 B/pulso)", "Perfil A (solo PDW_CORE, 40 B/pulso)"])
        self.f_csv = QtWidgets.QCheckBox("CSV (con la columna de verdad)")
        self.f_mcm = QtWidgets.QCheckBox("SITRADISER .mcm (hasta 20 millones de pulsos)")
        self.open_after = QtWidgets.QCheckBox("Abrir al terminar, con una capa por emisor (verdad)")
        self.open_after.setChecked(True)
        for w in (self.f_ng, self.f_prof, self.f_csv, self.f_mcm, self.open_after):
            fo.addRow("", w)
        self.est = QtWidgets.QLabel("")
        self.est.setWordWrap(True)
        fo.addRow(self.est)
        row.addWidget(g, 1)
        g = QtWidgets.QGroupBox("Señal I/Q segmentada (como la FPGA)")
        g.setCheckable(True)
        g.setChecked(False)
        self.sig_box = g
        fs_ = QtWidgets.QFormLayout(g)
        sc0 = SignalCfg()
        self.s_fs = _dspin(1, 1e5, sc0.fs_mhz, 3, " MHz")
        self.s_rf = _dspin(0, 1e6, sc0.rf_mhz, 3, " MHz")
        self.s_seg = _dspin(0.1, 1e6, sc0.seg_us, 3, " µs")
        self.s_pre = _dspin(0, 1e6, sc0.pre_us, 3, " µs")
        self.s_noise = _dspin(-250, 50, sc0.ruido_dbm, 1, " dBm")
        self.s_am = QtWidgets.QCheckBox("Grabar también la envolvente AM")
        self.s_mode = QtWidgets.QComboBox()
        self.s_mode.addItem("Fichero aparte .ngiq (grabación)", "externo")
        self.s_mode.addItem("Dentro del NG-PDW (extracto)", "interno")
        for lab, w in (("Muestreo:", self.s_fs), ("RF de sintonía:", self.s_rf), ("Segmento:", self.s_seg),
                       ("Pretrigger:", self.s_pre), ("Ruido del receptor:", self.s_noise), ("", self.s_am),
                       ("Señal:", self.s_mode)):
            fs_.addRow(lab, w)
        tip = QtWidgets.QLabel("Cada pulso dispara un segmento; los pulsos que caen dentro lo comparten. Se ven en "
                               "la señal los pulsos con |PF − RF| < 0,45·muestreo.")
        tip.setWordWrap(True)
        tip.setStyleSheet("color: #555;")
        fs_.addRow(tip)
        row.addWidget(g)
        for w in (self.s_fs, self.s_seg):
            w.valueChanged.connect(self._estimate)
        g.toggled.connect(self._estimate)
        self.s_am.toggled.connect(self._estimate)
        v.addLayout(row)
        self.res = QtWidgets.QLabel("")
        self.res.setWordWrap(True)
        v.addWidget(self.res)
        bb = QtWidgets.QHBoxLayout()
        bb.addStretch(1)
        self.b_run = QtWidgets.QPushButton("Simular")
        self.b_run.clicked.connect(self.run)
        bb.addWidget(self.b_run)
        c = QtWidgets.QPushButton("Cerrar")
        c.clicked.connect(self.reject)
        bb.addWidget(c)
        v.addLayout(bb)
        for w in (self.dur, ):
            w.valueChanged.connect(self._estimate)
        for w in (self.f_ng, self.f_csv, self.f_mcm):
            w.toggled.connect(self._estimate)
        self.f_prof.currentIndexChanged.connect(self._estimate)
        self._fill()

    # ------------------------------------------------------------- tabla
    def _fill(self):
        self.table.blockSignals(True)
        self.table.setRowCount(len(self.sc.emisores))
        for i, e in enumerate(self.sc.emisores):
            chk = QtWidgets.QTableWidgetItem()
            chk.setFlags(Qt.ItemIsUserCheckable | Qt.ItemIsEnabled)
            chk.setCheckState(Qt.Checked if e.activo else Qt.Unchecked)
            self.table.setItem(i, 0, chk)
            rate = 1e6 / np.mean(e.pri.pri) * (len(e.pri.grupo_us) if e.pri.tipo == 3 else 1)
            vals = [e.nombre, f"{PRI_TIPOS[e.pri.tipo]} · {_fmt(e.pri.pri)} µs", _fmt(e.pw.valores),
                    _fmt(e.pf.valores), SCAN_TIPOS[e.scan.tipo] + (f" · {_fmt([x / 1e6 for x in e.scan.periodo_us])} s"
                                                                  if e.scan.tipo else ""),
                    f"{e.pa_dbm:g}", f"{e.aoa_deg:g}", f"{rate:,.0f}".replace(",", ".")]
            for c, t in enumerate(vals, start=1):
                it = QtWidgets.QTableWidgetItem(t)
                it.setFlags(Qt.ItemIsSelectable | Qt.ItemIsEnabled)
                self.table.setItem(i, c, it)
        self.table.resizeColumnsToContents()
        self.table.blockSignals(False)
        self._estimate()

    def _toggled(self, it):
        if it.column() == 0:
            self.sc.emisores[it.row()].activo = it.checkState() == Qt.Checked
            self._estimate()

    def _row(self) -> int:
        r = self.table.currentRow()
        return r if 0 <= r < len(self.sc.emisores) else -1

    def add(self):
        d = EmitterDialog(EmitterCfg(f"Emisor {len(self.sc.emisores) + 1}"), self)
        if d.exec():
            self.sc.emisores.append(d.cfg)
            self._fill()

    def edit(self):
        r = self._row()
        if r < 0:
            return
        d = EmitterDialog(self.sc.emisores[r], self)
        if d.exec():
            self.sc.emisores[r] = d.cfg
            self._fill()

    def dup(self):
        r = self._row()
        if r >= 0:
            c = copy.deepcopy(self.sc.emisores[r])
            c.nombre += " (copia)"
            self.sc.emisores.insert(r + 1, c)
            self._fill()

    def remove(self):
        r = self._row()
        if r >= 0:
            del self.sc.emisores[r]
            self._fill()

    def example(self):
        self.sc.emisores = demo_emitters()
        self._fill()

    # --------------------------------------------------------- escenario
    def _collect(self) -> Scenario:
        sc = self.sc
        sc.nombre = self.nombre.text().strip() or "Escenario"
        sc.duracion_s = self.dur.value()
        sc.semilla = self.seed.value()
        sc.inicio_utc = self.fecha.dateTime().toUTC().toString(Qt.ISODate) if self.fecha_on.isChecked() else ""
        opt = lambda w, off: None if w.value() == off else w.value()
        sc.receptor = ReceiverCfg(self.r_sens.value(), opt(self.r_sat, -200), opt(self.r_fmin, 0), opt(self.r_fmax, 0),
                                  self.r_res.value(), self.r_stoa.value(), self.r_spw.value(), self.r_spf.value(),
                                  self.r_spa.value(), self.r_saoa.value(), self.r_dead.value(),
                                  self.r_sol.currentData())
        sc.senal = dict(activo=self.sig_box.isChecked(), fs_mhz=self.s_fs.value(), rf_mhz=self.s_rf.value(),
                        seg_us=self.s_seg.value(), pre_us=self.s_pre.value(), ruido_dbm=self.s_noise.value(),
                        am=self.s_am.isChecked(), modo=self.s_mode.currentData())
        return sc

    def _apply(self, sc: Scenario):
        self.sc = sc
        self.nombre.setText(sc.nombre)
        self.dur.setValue(sc.duracion_s)
        self.seed.setValue(sc.semilla)
        self.fecha_on.setChecked(bool(sc.inicio_utc))
        if sc.inicio_utc:
            self.fecha.setDateTime(QtCore.QDateTime.fromString(sc.inicio_utc.replace("Z", ""), Qt.ISODate))
        r = sc.receptor
        self.r_sens.setValue(r.sensibilidad_dbm)
        self.r_sat.setValue(-200 if r.saturacion_dbm is None else r.saturacion_dbm)
        self.r_fmin.setValue(r.f_min_mhz or 0)
        self.r_fmax.setValue(r.f_max_mhz or 0)
        for w, x in ((self.r_res, r.res_toa_ns), (self.r_stoa, r.sigma_toa_ns), (self.r_spw, r.sigma_pw_ns),
                     (self.r_spf, r.sigma_pf_mhz), (self.r_spa, r.sigma_pa_db), (self.r_saoa, r.sigma_aoa_deg),
                     (self.r_dead, r.tiempo_muerto_ns)):
            w.setValue(x)
        self.r_sol.setCurrentIndex(max(0, self.r_sol.findData(r.solapes)))
        s = SignalCfg(**sc.senal) if sc.senal else SignalCfg()
        self.sig_box.setChecked(s.activo)
        for w, x in ((self.s_fs, s.fs_mhz), (self.s_rf, s.rf_mhz), (self.s_seg, s.seg_us), (self.s_pre, s.pre_us),
                     (self.s_noise, s.ruido_dbm)):
            w.setValue(x)
        self.s_am.setChecked(s.am)
        self.s_mode.setCurrentIndex(max(0, self.s_mode.findData(s.modo)))
        self._fill()

    def load(self):
        p, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Cargar escenario", self.main._dir(), SCEN_FILTER)
        if not p:
            return
        try:
            import json
            with open(p, encoding="utf-8") as fh:
                d = json.load(fh)
            self._apply(Scenario.from_dict(d.get("escenario", d)))       # también el .escenario.json de una simulación
        except Exception as e:  # noqa: BLE001
            error_box(self, "Cargar escenario", e)

    def save_sc(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar escenario",
                                                     os.path.join(self.main._dir(), self.nombre.text() + ".json"),
                                                     SCEN_FILTER)
        if p:
            try:
                self._collect().save(p)
            except Exception as e:  # noqa: BLE001
                error_box(self, "Guardar escenario", e)

    def choose_out(self):
        p, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Fichero de salida", self.out.text(), "Todos (*)")
        if p:
            self.out.setText(os.path.splitext(p)[0])

    def _estimate(self):
        sc = self.sc
        rate = sum(1e6 / np.mean(e.pri.pri) * (len(e.pri.grupo_us) if e.pri.tipo == 3 else 1)
                   for e in sc.emisores if e.activo)
        n = rate * self.dur.value()
        size = 0.0
        if self.f_ng.isChecked():
            size += n * (60 if self.f_prof.currentIndex() == 0 else 40) * 1.005
        if self.f_csv.isChecked():
            size += n * 80
        if self.f_mcm.isChecked():
            size += n * 7 * 8 * 0.6
        if getattr(self, "sig_box", None) is not None and self.sig_box.isChecked():
            ns = self.s_seg.value() * self.s_fs.value()
            size += n * (75 + ns * (4 + (2 if self.s_am.isChecked() else 0)))   # como mucho un segmento por pulso
        txt = (f"Hasta {rate:,.0f} pulsos/s emitidos → como mucho {n:,.0f} pulsos (el scan y el receptor quitan "
               f"parte) · ≈ {size / 1e9:.2f} GB").replace(",", ".")
        if self.f_mcm.isChecked() and n > 20e6:
            txt += " · <b>el .mcm no admite tantos pulsos: use NG-PDW</b>"
        if n > 5e6 and self.open_after.isChecked():
            txt += " · abrir en PULPRO más de 5 millones de pulsos puede ser lento"
        self.est.setText(txt)

    # -------------------------------------------------------------- simular
    def run(self):
        from pulpro.sim.output import run
        sc = self._collect()
        fmts = [k for k, w in (("ngpdw", self.f_ng), ("csv", self.f_csv), ("mcm", self.f_mcm)) if w.isChecked()]
        if sc.senal.get("activo"):
            err = SignalCfg(**sc.senal).validate()
            if err:
                error_box(self, "Simular", "\n".join(err))
                return
            if "ngpdw" not in fmts:
                fmts.append("ngpdw")                     # la señal se indexa desde el NG-PDW
        if not fmts:
            error_box(self, "Simular", "Elija al menos un formato de salida")
            return
        if not any(e.activo for e in sc.emisores):
            error_box(self, "Simular", "No hay emisores activos")
            return
        base = self.out.text().strip()
        if not base:
            return
        os.makedirs(os.path.dirname(os.path.abspath(base)), exist_ok=True)
        prog = QtWidgets.QProgressDialog("Simulando…", "Abortar", 0, 1000, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)

        def cb(frac, st):
            prog.setValue(int(frac * 1000))
            prog.setLabelText(f"{frac * sc.duracion_s:,.1f} s de {sc.duracion_s:,.1f} s · "
                              f"{st['entregados']:,} pulsos".replace(",", "."))
            QtWidgets.QApplication.processEvents()
            return prog.wasCanceled()

        try:
            s = run(sc, base, fmts, profile="B" if self.f_prof.currentIndex() == 0 else "A",
                    csv_variant=self.main.settings.value("csv_variante", "es"), progress=cb)
        except Exception as e:  # noqa: BLE001
            prog.close()
            error_box(self, "Simular", e)
            return
        prog.close()
        per = " · ".join(f"{k}: {v:,}".replace(",", ".") for k, v in s["pulsos_por_emisor"].items())
        self.res.setText(
            (f"<b>{s['entregados']:,} pulsos</b> en {s['segundos']:.1f} s"
             f"{' (abortado)' if s['abortado'] else ''} · generados {s['generados']:,} · bajo sensibilidad "
             f"{s['bajo_sensibilidad']:,} · solapados {s['solapados']:,} · fuera de banda {s['fuera_de_banda']:,}"
             + (f" · {s['segmentos']:,} segmentos de señal ({s['bytes_senal'] / 1e6:,.1f} MB)"
                if "segmentos" in s else "")).replace(",", ".") + f"<br>{per}")
        self.main.log(f"Simulación «{sc.nombre}»: {s['entregados']} pulsos en {', '.join(s['ficheros'].values())}")
        if self.open_after.isChecked():
            path = s["ficheros"].get("ngpdw") or s["ficheros"].get("mcm")
            if path:
                self.main.open_mcm(path)
                truth_layers(self.main)


def truth_layers(main) -> int:
    """Una capa por emisor (y otra de espúreos) desde la verdad de la simulación del fichero abierto."""
    if main.prj is None:
        return 0
    t = truth_for(main.prj.pdw.source)
    if t is None:
        error_box(main, "Verdad de simulación", "El fichero abierto no tiene verdad de simulación "
                                                "(<raíz>.escenario.json y <raíz>.verdad.i16)")
        return 0
    meta, em, sp = t
    if em.size != len(main.prj.pdw):
        error_box(main, "Verdad de simulación", f"La verdad tiene {em.size} pulsos y el fichero {len(main.prj.pdw)}")
        return 0
    if main.prj.pdw.info.get("_reordenado"):
        error_box(main, "Verdad de simulación", "Los pulsos del fichero no estaban en orden: la verdad no se puede "
                                                "asociar pulso a pulso")
        return 0
    n = 0
    for i, name in enumerate(meta["emisores"]):
        idx = np.flatnonzero(em == i)
        if idx.size:
            main.layer_from_indices(f"Verdad · {name}", idx, "verdad de la simulación")
            n += 1
    if sp is not None and sp.any():
        main.layer_from_indices("Verdad · espúreos", np.flatnonzero(sp), "pulsos insertados (distrada)")
    return n
