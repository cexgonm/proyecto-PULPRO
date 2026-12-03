"""Análisis: automático (appresul), interpulso (appinter), scan (appscan/appscn) e informe (appword)."""
from __future__ import annotations

import html
import os
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pulpro.analysis import results as R
from pulpro.analysis import scan as S
from pulpro.analysis import scan_ae as AE
from pulpro.analysis.views import cluster2
from pulpro.gui.analysis_base import AnalysisDialog, SelectablePlot
from pulpro.gui.ecm_dialogs import BLUE, ORANGE, RED, hist_plot, spin
from pulpro.gui.widgets import busy, error_box, qcolor

Qt = QtCore.Qt


def fmt(v, nd=4):
    if v is None:
        return "—"
    if isinstance(v, (float, np.floating)):
        return f"{v:.{nd}g}" if abs(v) < 1e5 else f"{v:.{nd + 2}g}"
    return str(v)


def param_summary(r: R.ParamResult) -> dict:
    d = {"tipo": r.tipo, "minimo": r.minimo, "medio": r.medio, "maximo": r.maximo,
         "niveles": [[round(a, 4), round(b, 2)] for a, b in r.levels()]}
    if r.dat.robust_from is not None:
        d["clasificacion_sitradiser"] = R.DIST_NAMES.get(r.dat.robust_from)
    for k in ("PPG", "PGRI", "MPRF", "mPRF", "mdPRF", "ventana_grupos", "PVPRI_hz"):
        if r.extra.get(k) is not None:
            d[k] = float(r.extra[k])
    return d


def draw_levels(pw: pg.PlotWidget, r: R.ParamResult, unit: str):
    pw.clear()
    h, x = r.dat.h, r.dat.x
    if h.size:
        w = (x[1] - x[0]) if x.size > 1 else 1.0
        pw.addItem(pg.BarGraphItem(x=x, width=w, height=h, brush=qcolor(BLUE, 0.85), pen=None))
        lv = sorted(r.levels(), key=lambda t: -t[1])
        hh = float(h.max())
        for k, (v, p) in enumerate(lv[:12]):           # con muchos niveles solo los principales
            pw.plot([v, v], [0, hh * 1.05], pen=pg.mkPen(RED, width=1.5))
            if k < 6:
                t = pg.TextItem(f"{v:.5g} ({p:.0f} %)", color="#ffb0b0", anchor=(0, 1))
                t.setPos(v, hh * 1.05)
                pw.addItem(t)
    pw.setTitle(f"{r.name}: {r.tipo or 'sin resultado'}  ·  mín {fmt(r.minimo)}  medio {fmt(r.medio)}  "
                f"máx {fmt(r.maximo)} {unit}", color="#9fc5ff")


# ================================================================ AUTOMÁTICO + INTERPULSO
class InterpulseDialog(AnalysisDialog):
    """Pestaña «Automático» (res_auto + res_scn) y pestaña «Interpulso» con parámetros (appinter)."""

    TITLE = "Análisis automático e interpulso"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.results: dict[str, R.ParamResult] = {}
        self.scan = None
        self.robust = QtWidgets.QCheckBox("Clasificación robusta (PULPRO)")
        self.robust.setToolTip("Reclasifica distribuciones «multivaluadas» con muchos niveles como uniformes (random/"
                               "jitter) o gaussianas con un test de Kolmogorov-Smirnov. No está en SITRADISER: se "
                               "indica en el resultado cuando cambia la clasificación original.")
        self.robust.setChecked(True)
        self.root.itemAt(0).layout().insertWidget(6, self.robust)
        self.tabs = QtWidgets.QTabWidget()
        self.root.addWidget(self.tabs, 1)
        # ---- automático
        aw = QtWidgets.QWidget()
        al = QtWidgets.QVBoxLayout(aw)
        b = QtWidgets.QPushButton("Ejecutar análisis automático (PRI, PW, PF y scan)")
        b.clicked.connect(self.run_auto)
        al.addWidget(b)
        self.table = QtWidgets.QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(["Parámetro", "Tipo", "Mínimo", "Medio", "Máximo", "Niveles (valor · %)"])
        self.table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        self.table.setMaximumHeight(210)
        al.addWidget(self.table)
        grid = QtWidgets.QGridLayout()
        self.h_auto = {}
        for i, (k, u) in enumerate((("PRI", "µs"), ("PW", "µs"), ("PF", "MHz"))):
            p = hist_plot(k, u)
            self.h_auto[k] = (p, u)
            grid.addWidget(p, 0, i)
        al.addLayout(grid, 1)
        self.tabs.addTab(aw, "Automático")
        # ---- interpulso
        iw = QtWidgets.QWidget()
        il = QtWidgets.QHBoxLayout(iw)
        forms = QtWidgets.QVBoxLayout()
        # Valores iniciales de la pantalla original (appinter.fig): % de eliminación de espúreos = 1.
        self.pr = self._form(forms, "PRI", dict(R.PRI_DEFAULTS, esp=1.0), [("Mx", "PRI máxima (µs)"), ("mn", "PRI mínima (µs)"),
                                                            ("res", "Resolución (µs)"), ("esp", "% Eliminación espúreos"),
                                                            ("vppg", "Ventana grupos (µs, <0 auto)"),
                                                            ("detg", "Detección grupos (% pulsos)")], self.run_pri)
        self.pw_ = self._form(forms, "PW", dict(R.PW_DEFAULTS, esp=1.0), [("Mx", "PW máxima (µs)"), ("mn", "PW mínima (µs)"),
                                                           ("res", "Resolución (µs)"), ("esp", "% Eliminación espúreos")],
                              self.run_pw)
        self.pf_ = self._form(forms, "PF", dict(R.PF_DEFAULTS, Mx=0.0, mn=0.0, esp=1.0),
                              [("Mx", "PF máxima (MHz, 0 = dato)"), ("mn", "PF mínima (MHz, 0 = dato)"),
                               ("res", "Resolución (MHz)"), ("esp", "% Eliminación espúreos")], self.run_pf)
        self.rec_dtoa = QtWidgets.QCheckBox("Recalcular DTOAs")
        self.rec_dtoa.setChecked(True)
        self.rec_dtoa.setToolTip("Marcado: la DTOA se recalcula con los pulsos elegidos (TOA de la selección o capa).\n"
                                 "Desmarcado: se usan las DTOA de la captura completa tal como se ven en el editor\n"
                                 "(appinter: RINT_PRIrec).")
        self.pr["_box"].layout().insertRow(self.pr["_box"].layout().rowCount() - 1, self.rec_dtoa)
        forms.addStretch(1)
        il.addLayout(forms)
        right = QtWidgets.QVBoxLayout()
        self.h_int = hist_plot("", "")
        self.region = pg.LinearRegionItem(brush=qcolor("#ffe119", 0.12))
        self.region.setZValue(-5)
        right.addWidget(self.h_int, 3)
        rr = QtWidgets.QHBoxLayout()
        self.use_region = QtWidgets.QCheckBox("Intervalo marcado (arrastre los bordes amarillos)")
        self.use_region.toggled.connect(self._toggle_region)
        rr.addWidget(self.use_region)
        b = QtWidgets.QPushButton("Recalcular en el intervalo")
        b.setToolTip("Como los cursores de apphisto: estadísticos y niveles solo con los valores del intervalo")
        b.clicked.connect(self._recalc_region)
        rr.addWidget(b)
        rr.addStretch(1)
        right.addLayout(rr)
        self.stats = QtWidgets.QTableWidget(1, 11)
        self.stats.setHorizontalHeaderLabels(["N", "Media", "Desv.", "Mediana", "Mín", "Máx", "P5", "P95",
                                              "Asimetría", "Kurtosis", "CV %"])
        self.stats.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        self.stats.setMaximumHeight(62)
        right.addWidget(self.stats)
        self.int_txt = QtWidgets.QPlainTextEdit()
        self.int_txt.setReadOnly(True)
        self.int_txt.setMaximumHeight(200)
        right.addWidget(self.int_txt)
        il.addLayout(right, 1)
        self.tabs.addTab(iw, "Interpulso")
        # ---- PVPRI
        self.p_pv = hist_plot("PVPRI: DFT de la DTOA normalizada", "frecuencia de variación de la PRI (Hz)")
        self.p_pv.setLabel("left", "|X| / N")
        self.tabs.addTab(self.p_pv, "PVPRI")
        # ---- gráficas (rep_graficas / graf_res)
        gw = QtWidgets.QWidget()
        gl = QtWidgets.QVBoxLayout(gw)
        gh = QtWidgets.QHBoxLayout()
        gh.addWidget(QtWidgets.QLabel("Eje X:"))
        self.gx = QtWidgets.QComboBox()
        self.gx.addItems(["TOA", "Nº pulso"])
        self.gx.currentIndexChanged.connect(self.draw_graphs)
        gh.addWidget(self.gx)
        b = QtWidgets.QPushButton("Representar")
        b.clicked.connect(self.draw_graphs)
        gh.addWidget(b)
        self.g_lbl = QtWidgets.QLabel("En rojo, los pulsos dentro de los márgenes de PRI, PW y PF calculados (graf_res.m)")
        gh.addWidget(self.g_lbl, 1)
        for txt, fn in (("Seleccionar marcados", self._g_select), ("Capa con los marcados", self._g_layer)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            gh.addWidget(b)
        gl.addLayout(gh)
        self.g_plots = []
        glw = QtWidgets.QVBoxLayout()
        for k, lab in enumerate(("DTOA (µs)", "PA (V)", "PW (µs)", "PF (MHz)")):
            sp = self.register_plot(SelectablePlot("", lab))
            if k:
                sp.pw.setXLink(self.g_plots[0].pw)
            self.g_plots.append(sp)
            glw.addWidget(sp)
        gl.addLayout(glw, 1)
        self.tabs.addTab(gw, "Gráficas")
        self._marked = np.empty(0, dtype=np.int64)
        self._cur = None
        out = QtWidgets.QHBoxLayout()
        out.addStretch(1)
        b = QtWidgets.QPushButton("Guardar en resultados del proyecto")
        b.clicked.connect(self._store)
        out.addWidget(b)
        b = QtWidgets.QPushButton("Raster con la PRI principal")
        b.clicked.connect(self._raster)
        out.addWidget(b)
        self.root.addLayout(out)

    def _form(self, parent_layout, title, defaults, fields, fn):
        box = QtWidgets.QGroupBox(title)
        f = QtWidgets.QFormLayout(box)
        w = {}
        for key, lab in fields:
            v = defaults.get(key)
            s = spin(-1e9, 1e9, float(v if v is not None else 0.0), 4, 1)
            f.addRow(lab, s)
            w[key] = s
        mm = QtWidgets.QCheckBox("Realimentar (márgenes por percentiles)")
        mm.setChecked(True)
        mm.setToolTip("«Realimentar» de SITRADISER (detMm).\n"
                      "Marcado: descarta el 2-3 % de valores extremos y calcula los márgenes.\n"
                      "Desmarcado: usa los márgenes máximo y mínimo indicados.")
        f.addRow(mm)
        w["detMm"] = mm
        b = QtWidgets.QPushButton(f"Ejecutar {title}")
        b.clicked.connect(fn)
        f.addRow(b)
        parent_layout.addWidget(box)
        w["_box"] = box
        return w

    @staticmethod
    def _vals(w):
        out = {k: (1 if s.isChecked() else 0) if isinstance(s, QtWidgets.QCheckBox) else s.value()
               for k, s in w.items() if not k.startswith("_")}
        return out

    # ------------------------------------------------------------------ automático
    @busy
    def run_auto(self):
        idx = self.require(3)
        if idx is None:
            return
        pdw = self.main.prj.pdw
        toa = self.v("toa", idx)
        self.results = R.res_auto(toa, self.v("pw", idx) if pdw.has("pw") else None,
                                  self.v("pf", idx) if pdw.has("pf") else None, self.robust.isChecked())
        self.scan = S.res_scn(toa, self.v("pa", idx)) if pdw.has("pa") else None
        rows = list(self.results.values())
        self.table.setRowCount(len(rows) + (1 if self.scan else 0))
        for r_i, r in enumerate(rows):
            lv = "  ".join(f"{a:.5g} · {b:.0f} %" for a, b in r.levels()[:12])
            tipo = r.tipo + (f"  (SITRADISER: {R.DIST_NAMES[r.dat.robust_from]})" if r.dat.robust_from is not None else "")
            for c, val in enumerate([r.name, tipo, fmt(r.minimo, 6), fmt(r.medio, 6), fmt(r.maximo, 6), lv]):
                self.table.setItem(r_i, c, QtWidgets.QTableWidgetItem(val))
            p, u = self.h_auto[r.name]
            draw_levels(p, r, u)
        if self.scan:
            sc = self.scan
            vals = ["SCAN", sc.tipo, "", fmt(sc.periodo) + (" s" if sc.periodo else ""), "",
                    f"haz {fmt(sc.ancho_haz)} s = {fmt(sc.ancho_haz_grados)}º · {len(sc.beams or [])} haces"
                    if sc.ancho_haz is not None else f"{len(sc.beams) if sc.beams else 0} haces"]
            for c, val in enumerate(vals):
                self.table.setItem(len(rows), c, QtWidgets.QTableWidgetItem(val))
        self.table.resizeColumnsToContents()
        self.set_info(f"{idx.size} pulsos analizados")

    # ------------------------------------------------------------------ interpulso
    def _toggle_region(self, on):
        if on:
            if self.region not in self.h_int.items():
                self.h_int.addItem(self.region)
            if self._cur is not None:
                v = self._cur[1]
                lo, hi = np.percentile(v, [5, 95])
                self.region.setRegion((lo, hi))
        elif self.region in self.h_int.items():
            self.h_int.removeItem(self.region)

    def _fill_stats(self, v: np.ndarray):
        from scipy import stats as st
        v = np.asarray(v, float)
        v = v[np.isfinite(v)]
        if v.size == 0:
            return
        vals = [v.size, v.mean(), v.std(ddof=1) if v.size > 1 else 0, np.median(v), v.min(), v.max(),
                np.percentile(v, 5), np.percentile(v, 95), st.skew(v) if v.size > 2 else np.nan,
                st.kurtosis(v, fisher=False) if v.size > 3 else np.nan,
                100 * v.std() / abs(v.mean()) if v.mean() else np.nan]
        for c, x in enumerate(vals):
            self.stats.setItem(0, c, QtWidgets.QTableWidgetItem(str(int(x)) if c == 0 else fmt(float(x), 6)))

    def _recalc_region(self):
        if self._cur is None:
            error_box(self, self.TITLE, "Ejecute antes PRI, PW o PF")
            return
        name, v, toa = self._cur
        if not self.use_region.isChecked():
            self.use_region.setChecked(True)
            return
        lo, hi = self.region.getRegion()
        m = (v >= lo) & (v <= hi)
        if m.sum() < 3:
            error_box(self, self.TITLE, "Hay menos de 3 valores en el intervalo")
            return
        rob = self.robust.isChecked()
        if name == "PRI":
            t = np.concatenate(([0.0], np.cumsum(v[m])))     # como RINT_PRIrec: cumsum de las DTOA elegidas
            r = R.res_pri(t, dict(self._vals(self.pr), robust=rob, Mx=hi, mn=lo))
        elif name == "PW":
            r = R.res_pw(v[m], dict(self._vals(self.pw_), robust=rob, Mx=hi, mn=lo))
        else:
            r = R.res_pf(v[m], dict(self._vals(self.pf_), robust=rob, Mx=hi, mn=lo))
        self._show_int(r, "µs" if name != "PF" else "MHz", values=v[m], keep_region=True)
        self.int_txt.appendPlainText(f"(recalculado en [{lo:.6g}, {hi:.6g}]: {int(m.sum())} de {v.size} valores)")

    def _show_int(self, r: R.ParamResult, unit: str, values=None, toa=None, keep_region=False):
        self.results[r.name] = r
        if values is not None and not keep_region:
            self._cur = (r.name, np.asarray(values, float), toa)
        draw_levels(self.h_int, r, unit)
        if self.use_region.isChecked():
            self.h_int.addItem(self.region)
            if not keep_region:
                self._toggle_region(True)
        if values is not None:
            self._fill_stats(values)
        curve = r.extra.get("_pvpri_curve")
        self.p_pv.clear()
        if curve is not None and curve[0].size:
            self.p_pv.plot(curve[0], curve[1], pen=pg.mkPen(BLUE))
            fv = r.extra.get("PVPRI_hz")
            if fv:
                self.p_pv.addItem(pg.InfiniteLine(fv, angle=90, pen=pg.mkPen(RED)))
            self.p_pv.setTitle(f"PVPRI = {fv:.3f} Hz (periodo {1 / fv:.4g} s)" if fv else
                               "PVPRI: sin variación periódica de la PRI", color="#9fc5ff")
        lines = [f"{r.name}: {r.tipo}" + (f"   (SITRADISER: {R.DIST_NAMES[r.dat.robust_from]})"
                                          if r.dat.robust_from is not None else ""),
                 f"mínimo {fmt(r.minimo, 6)}  medio {fmt(r.medio, 6)}  máximo {fmt(r.maximo, 6)} {unit}",
                 f"{r.name}s detectados: {len(r.levels())}"]
        st = r.dat.stats if r.dat.ok else np.empty((0, 6))
        if r.levels():                                      # tabla de appinter: valor · % · std
            lines.append(f"  {r.name + 's':>12}   {'%':>7}   {'std':>9}")
            for i, (a, b) in enumerate(r.levels()):
                sd = float(st[i, 4]) if i < len(st) and st.shape[1] > 4 else float("nan")
                lines.append(f"  {a:>12.6g}   {b:>6.2f}%   {sd:>9.4g}")
        e = r.extra
        if e.get("PPG") is not None:
            lines.append(f"Grupos: PPG {e['PPG']:.0f} pulsos, PGRI {e['PGRI']:.4g} µs (ventana {e['ventana_grupos']:.4g} µs)")
        if e.get("MPRF"):
            lines.append(f"PRF: máx {e['MPRF']:.6g} Hz, media {e['mdPRF']:.6g} Hz, mín {e['mPRF']:.6g} Hz")
        if "PVPRI_hz" in e:
            lines.append(f"PVPRI: {e['PVPRI_hz']:.3f} Hz (periodo {1 / e['PVPRI_hz']:.4g} s)" if e["PVPRI_hz"]
                         else "PVPRI: sin variación periódica de la PRI")
        self.int_txt.setPlainText("\n".join(lines))

    def _pri_toa(self, idx):
        """TOA para el cálculo de PRI y sus DTOA. Con «Recalcular DTOAs» desmarcado se rehace el TOA
        acumulando las DTOA de la captura completa (appinter: ``cumsum(dtoa)``)."""
        toa = self.v("toa", idx)
        if self.rec_dtoa.isChecked():
            return toa, np.diff(toa)
        d = np.asarray(self.main.prj.pdw.values("dtoa", idx), float)[1:]
        return toa[0] + np.concatenate(([0.0], np.cumsum(d))), d

    @busy
    def run_pri(self):
        idx = self.require(3)
        if idx is not None:
            toa, d = self._pri_toa(idx)
            self._show_int(R.res_pri(toa, dict(self._vals(self.pr), robust=self.robust.isChecked())), "µs",
                           values=d, toa=toa)
            self.draw_graphs()

    @busy
    def run_pw(self):
        idx = self.require(3, ("toa", "pw"))
        if idx is not None:
            self._show_int(R.res_pw(self.v("pw", idx), dict(self._vals(self.pw_), robust=self.robust.isChecked())), "µs",
                           values=self.v("pw", idx))
            self.draw_graphs()

    @busy
    def run_pf(self):
        idx = self.require(3, ("toa", "pf"))
        if idx is not None:
            p = self._vals(self.pf_)
            if not p["Mx"]:
                p["Mx"] = None
            if not p["mn"]:
                p["mn"] = None
            self._show_int(R.res_pf(self.v("pf", idx), dict(p, robust=self.robust.isChecked())), "MHz",
                           values=self.v("pf", idx))
            self.draw_graphs()

    # ------------------------------------------------------------------ gráficas
    def _marked_mask(self, idx):
        """Pulsos dentro de los márgenes de los resultados (graf_res.m)."""
        pdw = self.main.prj.pdw
        m = np.ones(idx.size, bool)
        r = self.results.get("PRI")
        if r is not None and r.minimo is not None:
            d = np.round(np.asarray(pdw.values("dtoa", idx, local_dtoa=self.rec_dtoa.isChecked())), 3)
            lo = min(r.extra.get("PGRI") or r.minimo, r.minimo)
            m &= (d >= lo) & (d <= r.maximo)
        for k in ("PW", "PF"):
            r = self.results.get(k)
            if r is not None and r.minimo is not None and pdw.has(k.lower()):
                v = self.v(k.lower(), idx)
                m &= (v >= r.minimo) & (v <= r.maximo)
        return m

    def draw_graphs(self):
        idx = self.indices()
        if idx.size < 2:
            return
        pdw = self.main.prj.pdw
        mask = self._marked_mask(idx)
        self._marked = idx[mask]
        xs = self.v("toa", idx) if self.gx.currentIndex() == 0 else np.arange(1, idx.size + 1, dtype=float)
        for sp, key in zip(self.g_plots, ("dtoa", "pa", "pw", "pf")):
            sp.clear()
            if not pdw.has(key):
                continue
            y = np.asarray(pdw.values(key, idx, local_dtoa=True), float)
            sp.add_points(xs[~mask], y[~mask], idx[~mask], BLUE, 4, "o", "resto")
            sp.add_points(xs[mask], y[mask], idx[mask], RED, 5, "o", "en márgenes", z=2)
            sp.pw.setLabel("bottom", self.gx.currentText())
        self.g_lbl.setText(f"{int(mask.sum())} de {idx.size} pulsos dentro de los márgenes calculados "
                           f"({', '.join(k for k in ('PRI', 'PW', 'PF') if k in self.results) or 'sin resultados'})")

    def _g_select(self):
        if self._marked.size:
            self.main.set_selection(self._marked)

    def _g_layer(self):
        if self._marked.size:
            self.make_layer("Interpulso_margenes", self._marked, "pulsos dentro de los márgenes de PRI/PW/PF")

    def _store(self):
        if not self.results:
            error_box(self, self.TITLE, "No hay resultados que guardar")
            return
        s = {k: param_summary(r) for k, r in self.results.items()}
        if self.scan is not None:
            s["SCAN"] = scan_summary(self.scan)
        self.store("Interpulso", s)

    def _raster(self):
        r = self.results.get("PRI")
        if r is None or not r.levels():
            error_box(self, self.TITLE, "Calcule antes la PRI")
            return
        self.main.open_raster(r.levels()[0][0], self.src_idx)


GREEN_LINE = "#3cb44b"


def scan_summary(sc: S.ScanResult, ae=None) -> dict:
    out = scan_summary_sitra(sc)
    if ae:
        ests, per, why, typ = ae
        out["tecnicas"] = {e.method: e.period for e in ests}
        out.update(arp_consenso_s=per, scan_rate_hz=(1 / per if per else None), rpm=(60 / per if per else None),
                   consenso=why)
        if typ is not None:
            out.update(tipo_barshan_eravci=typ.tipo, kurtosis=round(typ.kurtosis, 3), lobulos=typ.n_beams,
                       ancho_haz_3db_grados=typ.beamwidth_deg)
    return out


def scan_summary_sitra(sc: S.ScanResult) -> dict:
    return {"tipo": sc.tipo, "periodo_s": sc.periodo, "rate_hz": sc.rate, "ancho_haz_s": sc.ancho_haz,
            "ancho_haz_grados": sc.ancho_haz_grados, "haces": len(sc.beams) if sc.beams else 0,
            "niveles": sc.niveles.round(4).tolist()}


# ======================================================================= SCAN
class ScanDialog(AnalysisDialog):
    TITLE = "Análisis de scan"

    def __init__(self, main, parent=None):
        super().__init__(main, parent)
        self.res = None
        self.beams = None
        self.bp = None
        self.beam_sel = None
        g = QtWidgets.QHBoxLayout()
        self.w = {}
        for key, lab, val, dec in (("Mx", "Scan máx (s)", 60.0, 3), ("mn", "Scan mín (s)", 0.05, 3),
                                   ("res", "Resolución (s)", 0.1, 4), ("esp", "Espúreos (%)", 10.0, 1),
                                   ("ventana", "Ventana haz (ms, 0 auto)", 0.0, 3), ("uhz", "Umbral haz (dB)", 3.0, 1),
                                   ("min_pulsos", "Mín. pulsos/haz", 5, 0),
                                   ("debiles_db", "Descartar haces débiles (dB, 0 no)", 6.0, 1)):
            g.addWidget(QtWidgets.QLabel(lab))
            s = spin(0, 1e6, val, dec, 1)
            self.w[key] = s
            g.addWidget(s)
        b = QtWidgets.QPushButton("Detectar haces")
        b.clicked.connect(self.detect)
        g.addWidget(b)
        self.conical = QtWidgets.QCheckBox("Buscar scan cónico (0,01–0,2 s)")
        self.conical.setToolTip("Las técnicas de autocorrelación y periodograma buscan por defecto periodos de\n"
                                "0,2 s a «Scan máx»; el scan cónico (5–100 Hz) necesita bajar el mínimo")
        g.addWidget(self.conical)
        b = QtWidgets.QPushButton("Ejecutar SCAN")
        b.clicked.connect(self.run)
        g.addWidget(b)
        self.root.addLayout(g)
        self.tabs = QtWidgets.QTabWidget()
        self.p_beams = self.register_plot(SelectablePlot("TOA (s)", "PA (V)"))
        self.tabs.addTab(self.p_beams, "Haces")
        bw = QtWidgets.QWidget()
        bl = QtWidgets.QVBoxLayout(bw)
        hb = QtWidgets.QHBoxLayout()
        b = QtWidgets.QPushButton("Clustering PW-PA de haces")
        b.setToolTip("Selecciona los haces del emisor dominante (cluster2 sobre anchura y amplitud de haz)")
        b.clicked.connect(self._cluster)
        hb.addWidget(b)
        b = QtWidgets.QPushButton("Todos los haces")
        b.clicked.connect(lambda: self._set_beam_sel(None))
        hb.addWidget(b)
        hb.addStretch(1)
        self.bsel_lbl = QtWidgets.QLabel("Marque haces con un rectángulo para usar solo esos en el análisis")
        hb.addWidget(self.bsel_lbl)
        bl.addLayout(hb)
        self.bp_sel = SelectablePlot("Anchura del haz (s)", "PA máx. del haz (V)")
        self.bp_sel.regionSelected.connect(self._beams_region)
        self.plots.append(self.bp_sel)
        bl.addWidget(self.bp_sel, 1)
        self.tabs.addTab(bw, "Parámetros de haz")
        self.p_hist = hist_plot("Histograma de periodos de scan", "periodo (s)")
        self.tabs.addTab(self.p_hist, "Periodos")
        self.p_dft = pg.PlotWidget(title="DFT de los máximos de haz")
        self.p_dft.setLabel("bottom", "frecuencia de scan (Hz)")
        self.p_dft.showGrid(x=True, y=True, alpha=0.25)
        self.tabs.addTab(self.p_dft, "DFT")
        self.p_shape = pg.PlotWidget(title="Formas de los lóbulos de scan")
        self.p_shape.setLabel("bottom", "tiempo respecto al centro del haz (s)")
        self.p_shape.setLabel("left", "amplitud (dB)")
        self.p_shape.showGrid(x=True, y=True, alpha=0.25)
        self.tabs.addTab(self.p_shape, "Formas de haz")
        # ---- técnicas de periodo y tipo (PULPRO)
        tw = QtWidgets.QWidget()
        tl = QtWidgets.QVBoxLayout(tw)
        self.ae_table = QtWidgets.QTableWidget(0, 6)
        self.ae_table.setHorizontalHeaderLabels(["Técnica", "Periodo (s)", "Scan rate (Hz)", "rpm", "°/s",
                                                 "Calidad / nota"])
        self.ae_table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        self.ae_table.setMaximumHeight(150)
        tl.addWidget(self.ae_table)
        self.ae_lbl = QtWidgets.QLabel("")
        self.ae_lbl.setWordWrap(True)
        tl.addWidget(self.ae_lbl)
        pg_row = QtWidgets.QHBoxLayout()
        self.p_ac = hist_plot("Autocorrelación normalizada de la PA (Barshan-Eravci)", "retardo (s)")
        self.p_ac.setLabel("left", "r[l]")
        self.p_hps = hist_plot("Periodograma con suma de armónicos (HPS)", "frecuencia de scan (Hz)")
        self.p_hps.setLabel("left", "HPS (norm.)")
        self.p_prof = hist_plot("Periodo promediado y lóbulos principales", "tiempo en el periodo (s)")
        self.p_prof.setLabel("left", "PA normalizada")
        for p in (self.p_ac, self.p_hps, self.p_prof):
            pg_row.addWidget(p)
        tl.addLayout(pg_row, 1)
        self.tabs.addTab(tw, "Técnicas ARP / tipo")
        self.ae = None
        self.root.addWidget(self.tabs, 1)
        out = QtWidgets.QHBoxLayout()
        self.res_lbl = QtWidgets.QLabel("")
        self.res_lbl.setStyleSheet("font-weight:bold; color:#9fc5ff")
        out.addWidget(self.res_lbl, 1)
        for txt, fn in (("Seleccionar pulsos de los haces", self._select), ("Capa con los haces", self._layer),
                        ("Guardar resultado", self._store)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            out.addWidget(b)
        self.root.addLayout(out)

    def _p(self):
        p = {k: s.value() for k, s in self.w.items()}
        p["ventana"] = p["ventana"] * 1000 if p["ventana"] else None      # ms → µs
        p["min_pulsos"] = int(p["min_pulsos"])
        return p

    @busy
    def detect(self):
        idx = self.require(10, ("toa", "pa"))
        if idx is None:
            return
        p = self._p()
        toa, pa = self.v("toa", idx), self.v("pa", idx)
        self.beams = S.scn_haz(toa, p["ventana"], p["min_pulsos"])
        self.bp = S.scn_par(toa, pa, self.beams, p["uhz"])
        self.beam_sel = None
        self.p_beams.clear()
        self.p_beams.add_layer_points(self.main.prj, idx, lambda i: self.v("toa", i) / 1e6, lambda i: self.v("pa", i))
        for k in range(len(self.beams)):
            s, c = self.beams.start[k], self.beams.count[k]
            self.p_beams.pw.plot(toa[s:s + c] / 1e6, pa[s:s + c], pen=pg.mkPen(BLUE, width=1))
        if self.bp.toa.size:
            self.p_beams.pw.addItem(pg.ScatterPlotItem(self.bp.toa, self.bp.pa, symbol="t", size=10,
                                                       brush=qcolor(RED), pen=None))
        self.p_beams.pw.setTitle(f"{len(self.beams)} haces detectados (ventana {self.beams.window / 1000:.4g} ms)",
                                 color="#9fc5ff")
        self.p_beams.show_selection(self.main.selection)
        self._draw_bp()
        self.set_info(f"{len(self.beams)} haces")

    def _draw_bp(self):
        self.bp_sel.clear()
        if self.bp is None or self.bp.toa.size == 0:
            return
        allb = np.arange(self.bp.toa.size)
        self.bp_sel.add_points(self.bp.width, self.bp.pa, allb, BLUE, 7, "o", "haces")
        if self.beam_sel is not None:
            m = np.isin(self.bp.beam, self.beam_sel)
            self.bp_sel.pw.addItem(pg.ScatterPlotItem(self.bp.width[m], self.bp.pa[m], pen=pg.mkPen(RED, width=1.5),
                                                      brush=None, size=11))
        n = self.bp.toa.size if self.beam_sel is None else int(np.isin(self.bp.beam, self.beam_sel).sum())
        self.bsel_lbl.setText(f"Haces totales: {self.bp.toa.size} · en el análisis: {n}")

    def _set_beam_sel(self, sel):
        self.beam_sel = None if sel is None else np.asarray(sel, dtype=int)
        self._draw_bp()

    def _beams_region(self, rows, mods):
        if self.bp is not None:
            self._set_beam_sel(self.bp.beam[rows])

    def _cluster(self):
        if self.bp is None or self.bp.toa.size < 3:
            error_box(self, self.TITLE, "Detecte antes los haces")
            return
        r = cluster2(self.bp.width, self.bp.pa)
        if r is not None:
            self._set_beam_sel(self.bp.beam[r.idx])

    @busy
    def run(self):
        idx = self.require(10, ("toa", "pa"))
        if idx is None:
            return
        if self.beams is None:
            self.detect()
        toa, pa = self.v("toa", idx), self.v("pa", idx)
        self.res = S.res_scn(toa, pa, self._p(), self.beam_sel)
        sc = self.res
        self.p_hist.clear()
        if sc.hist_h.size:
            w = sc.hist_x[1] - sc.hist_x[0] if sc.hist_x.size > 1 else 1
            self.p_hist.addItem(pg.BarGraphItem(x=sc.hist_x, width=w, height=sc.hist_h, brush=qcolor(BLUE, .85), pen=None))
            for v, pc in sc.niveles:
                self.p_hist.plot([v, v], [0, sc.hist_h.max() * 1.05], pen=pg.mkPen(RED, width=1.5))
                t = pg.TextItem(f"{v:.3f} s ({pc:.0f} %)", color="#ffb0b0", anchor=(0, 1))
                t.setPos(v, sc.hist_h.max() * 1.05)
                self.p_hist.addItem(t)
        self.p_dft.clear()
        if sc.dft_h.size:
            self.p_dft.plot(sc.dft_f, sc.dft_h, pen=pg.mkPen(BLUE))
            if sc.fscan_dft:
                k = int(np.argmin(np.abs(sc.dft_f - sc.fscan_dft)))
                self.p_dft.plot([sc.fscan_dft], [sc.dft_h[k]], pen=None, symbol="o", symbolBrush=RED)
                self.p_dft.setTitle(f"DFT: frecuencia de scan {sc.fscan_dft:.3f} Hz", color="#9fc5ff")
        self.p_shape.clear()
        if sc.beams is not None and len(sc.beams):
            which = sc.params.beam if sc.params is not None else None
            curves, (fx, fy) = S.scn_shapes(toa, pa, sc.beams, which)
            for t, a in curves[:200]:
                self.p_shape.plot(t, a, pen=pg.mkPen(qcolor(ORANGE, 0.35)))
            if fx.size:
                self.p_shape.plot(fx, fy, pen=pg.mkPen(RED, width=2))
        txt = f"SITRADISER: {sc.tipo}"
        if sc.periodo:
            txt += f" · periodo {sc.periodo:.4f} s ({sc.rate:.4f} Hz, {sc.rate * 60:.2f} rpm)"
        if sc.ancho_haz is not None:
            txt += f" · ancho de haz {sc.ancho_haz * 1000:.2f} ms" + (
                f" = {sc.ancho_haz_grados:.2f}º" if sc.ancho_haz_grados else "")
        self._run_ae(toa, pa, sc)
        if self.ae and self.ae[1]:
            per, typ = self.ae[1], self.ae[3]
            txt += (f"   ‖   CONSENSO: ARP {per:.3f} s · scan rate {1 / per:.4f} Hz = {60 / per:.2f} rpm"
                    + (f" · {typ.tipo}" if typ else ""))
        self.res_lbl.setText(txt)

    def _run_ae(self, toa, pa, sc):
        p = self._p()
        pmin = 0.01 if self.conical.isChecked() else max(0.2, min(p["mn"], 0.2))
        ests, per, why, typ, (x, ts) = AE.analyze(toa, pa, pmin=pmin, pmax=max(p["Mx"], 1.0),
                                                  sitradiser_period=sc.periodo)
        self.ae = (ests, per, why, typ)
        rows = list(ests) + [AE.PeriodEstimate("CONSENSO", per, note=why)]
        self.ae_table.setRowCount(len(rows))
        for r, e in enumerate(rows):
            vals = [e.method, fmt(e.period, 6), fmt(e.rate_hz, 5), fmt(e.rpm, 5),
                    fmt(360.0 * e.rate_hz, 5) if e.rate_hz else "—",
                    (f"{e.score:.3f} · " if e.score else "") + e.note]
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if e.method == "CONSENSO":
                    f = it.font()
                    f.setBold(True)
                    it.setFont(f)
                self.ae_table.setItem(r, c, it)
        self.ae_table.resizeColumnsToContents()
        if typ is not None:
            self.ae_lbl.setText(
                f"<b>Tipo (Barshan-Eravci): {typ.tipo}</b> · kurtosis {typ.kurtosis:.2f} (≈1,5 cónico; alta con "
                f"lóbulos marcados) · lóbulos principales {typ.n_beams} · variación de amplitud "
                f"{fmt(typ.amp_var) if typ.amp_var < 100 else '—'} · relación de tiempos "
                f"{fmt(typ.time_ratio) if typ.time_ratio < 100 else '—'} · ancho de haz −3 dB "
                f"{typ.beamwidth_s * 1000:.1f} ms" + (f" = {typ.beamwidth_deg:.2f}°" if typ.beamwidth_deg else "")
                + f" · {typ.periods_averaged} periodos promediados")
        else:
            self.ae_lbl.setText("Sin periodo de scan: no se puede clasificar el tipo")
        self.p_ac.clear()
        self.p_hps.clear()
        self.p_prof.clear()
        ac, hp = ests[0], ests[1]
        if ac.curve_x.size:
            self.p_ac.plot(ac.curve_x, ac.curve_y, pen=pg.mkPen(BLUE))
        if hp.curve_x.size:
            self.p_hps.plot(hp.curve_x, hp.curve_y, pen=pg.mkPen(BLUE))
        for e, plot, xv in ((ac, self.p_ac, lambda q: q), (hp, self.p_hps, lambda q: 1 / q)):
            if e.period:
                plot.addItem(pg.InfiniteLine(xv(e.period), angle=90, pen=pg.mkPen(RED)))
        if per:
            self.p_ac.addItem(pg.InfiniteLine(per, angle=90, pen=pg.mkPen(GREEN_LINE, style=Qt.DashLine)))
        if typ is not None:
            self.p_prof.plot(typ.profile_t, typ.profile, pen=pg.mkPen(ORANGE))
            for bpos in typ.beam_positions:
                self.p_prof.addItem(pg.InfiniteLine(bpos, angle=90, pen=pg.mkPen(RED, style=Qt.DashLine)))

    def _beam_pulses(self):
        if self.beams is None or len(self.beams) == 0:
            error_box(self, self.TITLE, "Detecte antes los haces")
            return None
        return self.src_idx[self.beams.pulses(self.beam_sel)]

    def _select(self):
        p = self._beam_pulses()
        if p is not None:
            self.main.set_selection(p)

    def _layer(self):
        p = self._beam_pulses()
        if p is not None:
            self.make_layer("Haces_scan", p, "pulsos de los haces de scan")

    def _store(self):
        if self.res is not None:
            self.store("Scan", scan_summary(self.res, self.ae))


# ===================================================================== INFORME
def report_html(prj, title: str = "Informe de análisis") -> str:
    """Informe HTML de los resultados guardados (equivalente a appword, que generaba un .doc)."""
    def esc(x):
        return html.escape(str(x))

    src = prj.pdw.source or "(sintético)"
    parts = [f"<html><head><meta charset='utf-8'><title>{esc(title)}</title>"
             "<style>body{font-family:Segoe UI,Arial;margin:24px;color:#222}"
             "table{border-collapse:collapse;margin:6px 0 14px}td,th{border:1px solid #bbb;padding:3px 8px;"
             "font-size:13px}th{background:#e8eef8;text-align:left}h2{border-bottom:2px solid #3d6fd6}"
             ".k{color:#555}</style></head><body>",
             f"<h1>{esc(title)}</h1>",
             f"<p class='k'>PULPRO · {datetime.now():%d/%m/%Y %H:%M} · captura {esc(src)} · {len(prj.pdw)} PDWs</p>"]
    info = {k: v for k, v in prj.pdw.info.items() if not str(k).startswith("_")}
    if info:
        parts.append("<h2>Datos de la captura</h2><table>" + "".join(
            f"<tr><th>{esc(k)}</th><td>{esc(v)}</td></tr>" for k, v in info.items()) + "</table>")
    ws = prj.ws
    parts.append("<h2>Capas</h2><table><tr><th>Capa</th><th>Tipo</th><th>PDWs</th><th>Definición</th></tr>" + "".join(
        f"<tr><td>{esc(l.name)}</td><td>{esc(l.kind)}</td><td>{ws.indices(l.id).size}</td>"
        f"<td>{esc(ws.describe_rule(l))}</td></tr>" for l in ws.ordered()) + "</table>")
    ents = list(prj.explorer.entities.values())
    if ents:
        parts.append("<h2>Signal Explorer</h2><table><tr><th>Entidad</th><th>Clase</th><th>PDWs</th></tr>" + "".join(
            f"<tr><td>{esc(e.name)}</td><td>{esc(e.kind)}</td><td>{prj.explorer.indices(e.id).size}</td></tr>"
            for e in ents) + "</table>")
    if prj.pri_results:
        parts.append("<h2>Cálculos de PRI</h2><table><tr><th>Fecha</th><th>Método</th><th>Datos</th>"
                     "<th>PRI (µs) · pulsos</th></tr>")
        for r in prj.pri_results:
            pris = ", ".join(f"{p:.4f} ({n})" for p, n in zip(r.get("pris", [])[:12], r.get("pulsos_por_pri", [])))
            parts.append(f"<tr><td>{esc(r.get('fecha', ''))}</td><td>{esc(r.get('algoritmo', ''))}</td>"
                         f"<td>{esc(r.get('datos', ''))}</td><td>{esc(pris)}</td></tr>")
        parts.append("</table>")
    if prj.analysis_results:
        parts.append("<h2>Resultados de análisis</h2>")
        for r in prj.analysis_results:
            parts.append(f"<h3>{esc(r.get('tipo'))} — {esc(r.get('datos'))} ({r.get('npulsos')} pulsos, "
                         f"{esc(r.get('fecha'))})</h3>")
            body = {k: v for k, v in r.items() if k not in ("tipo", "datos", "npulsos", "fecha")}
            parts.append(_dict_table(body))
    else:
        parts.append("<p><i>No hay resultados de análisis guardados. Use «Guardar resultado» en las ventanas de "
                     "análisis.</i></p>")
    parts.append("</body></html>")
    return "".join(parts)


def _dict_table(d: dict) -> str:
    rows = []
    for k, v in d.items():
        if isinstance(v, dict):
            cell = _dict_table(v)
        elif isinstance(v, list) and v and isinstance(v[0], list):
            cell = "<br>".join(" · ".join(fmt(x, 6) if isinstance(x, float) else html.escape(str(x)) for x in row)
                               for row in v)
        elif isinstance(v, float):
            cell = fmt(v, 6)
        else:
            cell = html.escape(str(v))
        rows.append(f"<tr><th>{html.escape(str(k))}</th><td>{cell}</td></tr>")
    return "<table>" + "".join(rows) + "</table>"


class ReportDialog(QtWidgets.QDialog):
    """Vista previa del informe con opción de guardarlo (.html, se abre también con Word)."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Informe de resultados")
        self.resize(1000, 800)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        v = QtWidgets.QVBoxLayout(self)
        h = QtWidgets.QHBoxLayout()
        h.addWidget(QtWidgets.QLabel("Título:"))
        self.title = QtWidgets.QLineEdit("Informe de análisis")
        h.addWidget(self.title, 1)
        b = QtWidgets.QPushButton("Actualizar")
        b.clicked.connect(self.refresh)
        h.addWidget(b)
        b = QtWidgets.QPushButton("Borrar resultados guardados…")
        b.clicked.connect(self._clear)
        h.addWidget(b)
        b = QtWidgets.QPushButton("Guardar informe…")
        b.clicked.connect(self.save)
        h.addWidget(b)
        v.addLayout(h)
        self.view = QtWidgets.QTextBrowser()
        self.view.setStyleSheet("background:white; color:black")
        v.addWidget(self.view, 1)
        self.refresh()

    def refresh(self):
        self.html = report_html(self.main.prj, self.title.text())
        self.view.setHtml(self.html)

    def _clear(self):
        if QtWidgets.QMessageBox.question(self, "Informe", "¿Borrar todos los resultados de análisis guardados en "
                                          "el proyecto?") == QtWidgets.QMessageBox.Yes:
            self.main.prj.analysis_results.clear()
            self.refresh()

    def save(self):
        base = os.path.splitext(self.main.prj.pdw.source or os.path.join(self.main._dir(), "informe"))[0]
        path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar informe", base + "_informe.html",
                                                        "Informe HTML (*.html)")
        if not path:
            return
        self.refresh()
        with open(path, "w", encoding="utf-8") as fh:
            fh.write(self.html)
        self.main.log(f"Informe guardado en {path}")
        QtGui.QDesktopServices.openUrl(QtCore.QUrl.fromLocalFile(path))
