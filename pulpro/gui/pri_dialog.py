"""Ventana de cálculo de PRI con selección de algoritmo, ficha técnica y comparativa."""
from __future__ import annotations

import html
from datetime import datetime

import numpy as np
import pyqtgraph as pg
from PySide6 import QtCore, QtGui, QtWidgets

from pulpro import pri
from pulpro.gui.widgets import busy, error_box, plain_axes

Qt = QtCore.Qt
STAR = "★"


def info_html(alg) -> str:
    i = alg.info
    g = "".join(f"<li>{html.escape(x)}</li>" for x in i.gains)
    l = "".join(f"<li>{html.escape(x)}</li>" for x in i.losses)
    refs = "".join(f"<li>{html.escape(r)}</li>" for r in i.references)
    rat = " · ".join(f"{lab}: {STAR * i.ratings.get(k, 0)}{'☆' * (5 - i.ratings.get(k, 0))}"
                     for k, lab in pri.RATING_KEYS)
    return (
        f"<h3 style='margin:2px'>{html.escape(i.name)}</h3>"
        f"<p style='margin:2px'><b>Familia:</b> {html.escape(i.family)} &nbsp; "
        f"<b>Complejidad:</b> {html.escape(i.complexity)} &nbsp; "
        f"<b>Descubre el PRI:</b> {'sí' if i.discovers else 'no (hay que darle el PRI)'}</p>"
        f"<p style='margin:4px 2px'>{html.escape(i.summary)}</p>"
        f"<p style='margin:2px;color:#3cb44b'><b>Aporta frente a los demás</b></p><ul style='margin-top:0'>{g}</ul>"
        f"<p style='margin:2px;color:#e6194b'><b>Empeora frente a los demás</b></p><ul style='margin-top:0'>{l}</ul>"
        f"<p style='margin:2px'><b>Recomendado para:</b> {html.escape(i.best_for)}</p>"
        f"<p style='margin:2px;font-size:small'>{rat}</p>"
        f"<p style='margin:2px;font-size:small'><b>Origen:</b> {html.escape(i.origin)}</p>"
        + (f"<ul style='font-size:small'>{refs}</ul>" if refs else "")
    )


class PriDialog(QtWidgets.QDialog):
    createLayers = QtCore.Signal(object)       # lista de dicts {nombre, idx, nota}
    selectPulses = QtCore.Signal(object)       # índices RAW
    openRaster = QtCore.Signal(float, object)  # PRI, índices RAW

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Cálculo de PRI")
        self.resize(1300, 820)
        self.setWindowFlag(Qt.WindowMaximizeButtonHint, True)
        self.result = None
        self.src_idx = np.empty(0, dtype=np.int64)
        self.widgets: dict[str, QtWidgets.QWidget] = {}

        root = QtWidgets.QHBoxLayout(self)
        split = QtWidgets.QSplitter(Qt.Horizontal)
        root.addWidget(split)

        # ---------------------------------------------------- panel izquierdo
        left = QtWidgets.QWidget()
        lv = QtWidgets.QVBoxLayout(left)
        form = QtWidgets.QFormLayout()
        self.source = QtWidgets.QComboBox()
        form.addRow("Datos:", self.source)
        self.alg = QtWidgets.QComboBox()
        for a in pri.all_algorithms():
            self.alg.addItem(a.info.name, a.info.key)
        self.alg.currentIndexChanged.connect(self._on_alg)
        form.addRow("Método:", self.alg)
        lv.addLayout(form)
        self.info = QtWidgets.QTextBrowser()
        self.info.setOpenExternalLinks(True)
        lv.addWidget(self.info, 3)
        box = QtWidgets.QGroupBox("Parámetros")
        self.params_form = QtWidgets.QFormLayout(box)
        sc = QtWidgets.QScrollArea()
        sc.setWidgetResizable(True)
        sc.setWidget(box)
        lv.addWidget(sc, 2)
        hb = QtWidgets.QHBoxLayout()
        self.btn_run = QtWidgets.QPushButton("Calcular")
        self.btn_run.setDefault(True)
        self.btn_run.clicked.connect(self.run)
        self.btn_def = QtWidgets.QPushButton("Valores por defecto")
        self.btn_def.clicked.connect(self._on_alg)
        self.btn_cmp = QtWidgets.QPushButton("Comparar todos")
        self.btn_cmp.setToolTip("Ejecuta todos los métodos con sus parámetros por defecto sobre los mismos datos")
        self.btn_cmp.clicked.connect(self.compare_all)
        hb.addWidget(self.btn_run)
        hb.addWidget(self.btn_def)
        hb.addWidget(self.btn_cmp)
        lv.addLayout(hb)
        split.addWidget(left)

        # ------------------------------------------------------ panel derecho
        self.tabs = QtWidgets.QTabWidget()
        res = QtWidgets.QWidget()
        rv = QtWidgets.QVBoxLayout(res)
        top = QtWidgets.QHBoxLayout()
        top.addWidget(QtWidgets.QLabel("Curva:"))
        self.spec_sel = QtWidgets.QComboBox()
        self.spec_sel.currentIndexChanged.connect(self._draw_spectrum)
        top.addWidget(self.spec_sel, 1)
        rv.addLayout(top)
        self.plot = pg.PlotWidget()
        self.plot.showGrid(x=True, y=True, alpha=0.25)
        plain_axes(self.plot.getPlotItem())
        rv.addWidget(self.plot, 3)
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["PRI (µs)", "Pico (µs)", "Pulsos", "Jitter (%)", "Cobertura", "Nota", ""])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        self.table.itemSelectionChanged.connect(self._mark_selected)
        rv.addWidget(self.table, 2)
        acts = QtWidgets.QHBoxLayout()
        for txt, fn, tip in (
            ("Crear capas con los trenes", self._create_layers, "Una capa estática por tren seleccionado (o por todos)"),
            ("Seleccionar pulsos", self._select_pulses, "Pasa los pulsos de los trenes a la selección del editor"),
            ("Usar PRI en método clásico", self._to_classic, "Copia el PRI a pri_saca para extraerlo con C, D, T"),
            ("Raster con este PRI", self._raster, "Abre el raster TOA módulo PRI"),
            ("Asignar PRI precalculado", self._assign_pattern,
             "Guarda el patrón PRI (tipo, mín/máx, niveles) en los pulsos de los trenes: se grabará en el "
             "bloque PDW_PRI_PATTERN de NG-PDW"),
        ):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(fn)
            acts.addWidget(b)
        rv.addLayout(acts)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        rv.addWidget(self.log, 1)
        self.tabs.addTab(res, "Resultado")

        cmp_w = QtWidgets.QWidget()
        cv = QtWidgets.QVBoxLayout(cmp_w)
        cv.addWidget(QtWidgets.QLabel("Valoración cualitativa (0-5) según la documentación del proyecto"))
        self.cmp_static = QtWidgets.QTableWidget()
        cv.addWidget(self.cmp_static, 2)
        cv.addWidget(QtWidgets.QLabel("Resultados de «Comparar todos» sobre los datos actuales"))
        self.cmp_run = QtWidgets.QTableWidget(0, 6)
        self.cmp_run.setHorizontalHeaderLabels(["Método", "Tiempo (s)", "Trenes", "PDWs explicados", "% explicado", "PRIs (µs)"])
        self.cmp_run.horizontalHeader().setSectionResizeMode(5, QtWidgets.QHeaderView.Stretch)
        cv.addWidget(self.cmp_run, 2)
        self.tabs.addTab(cmp_w, "Comparativa")
        split.addWidget(self.tabs)
        split.setSizes([480, 820])
        self._fill_static_comparison()
        self._on_alg()

    # ------------------------------------------------------------- fuentes
    def set_sources(self, sources: list[tuple[str, object]], default: int = 0) -> None:
        """``sources``: lista de (etiqueta, función que devuelve índices RAW)."""
        self._sources = sources
        self.source.clear()
        for label, _ in sources:
            self.source.addItem(label)
        self.source.setCurrentIndex(max(0, min(default, len(sources) - 1)))

    def _source_indices(self) -> np.ndarray:
        i = self.source.currentIndex()
        if i < 0:
            return np.empty(0, dtype=np.int64)
        return np.asarray(self._sources[i][1](), dtype=np.int64)

    # ------------------------------------------------------------ parámetros
    def current_alg(self):
        return pri.get(self.alg.currentData())

    def _on_alg(self, *_):
        alg = self.current_alg()
        self.info.setHtml(info_html(alg))
        while self.params_form.rowCount():
            self.params_form.removeRow(0)
        self.widgets = {}
        for p in alg.info.params:
            if p.kind == "bool":
                w = QtWidgets.QCheckBox()
                w.setChecked(bool(p.default))
            elif p.kind == "int":
                w = QtWidgets.QSpinBox()
                w.setRange(int(p.minimum), int(min(p.maximum, 2**31 - 1)))
                w.setSingleStep(int(max(1, p.step)))
                w.setValue(int(p.default))
            else:
                w = QtWidgets.QDoubleSpinBox()
                w.setDecimals(p.decimals)
                w.setRange(p.minimum, p.maximum)
                w.setSingleStep(p.step)
                w.setValue(float(p.default))
            w.setToolTip(p.help)
            lab = QtWidgets.QLabel(p.label)
            lab.setToolTip(p.help)
            self.params_form.addRow(lab, w)
            self.widgets[p.key] = w

    def params(self) -> dict:
        out = {}
        for k, w in self.widgets.items():
            if isinstance(w, QtWidgets.QCheckBox):
                out[k] = w.isChecked()
            else:
                out[k] = w.value()
        return out

    def set_param(self, key: str, value) -> None:
        w = self.widgets.get(key)
        if w is None:
            return
        if isinstance(w, QtWidgets.QCheckBox):
            w.setChecked(bool(value))
        else:
            w.setValue(value)

    # ------------------------------------------------------------- cálculo
    @busy
    def run(self) -> None:
        idx = self._source_indices()
        if idx.size < 4:
            error_box(self, "PRI", "No hay suficientes pulsos en los datos elegidos")
            return
        toa = self.main.prj.pdw.get("toa")[idx]
        alg = self.current_alg()
        try:
            res = alg.run(toa, self.params())
        except Exception as e:  # noqa: BLE001 - se informa al usuario
            error_box(self, "PRI", e)
            return
        self.src_idx = idx
        self.result = res
        self._show_result()
        summ = res.summary()
        summ["datos"] = self.source.currentText()
        summ["fecha"] = datetime.now().isoformat(timespec="seconds")
        self.main.prj.pri_results.append(summ)
        self.main.log(f"PRI [{alg.info.name}] sobre {self.source.currentText()}: "
                      f"{len(res.candidates)} trenes en {res.elapsed:.2f} s")

    def _show_result(self) -> None:
        res = self.result
        self.log.setPlainText(
            f"{res.algorithm}\n{res.n_input} pulsos · {res.elapsed:.3f} s · "
            f"{res.explained} pulsos explicados ({100 * res.explained / max(res.n_input, 1):.1f} %)\n"
            + "\n".join(res.log))
        self.table.setRowCount(len(res.candidates))
        for r, c in enumerate(res.candidates):
            vals = [f"{c.pri:.4f}", "" if c.pri_peak is None else f"{c.pri_peak:.3f}", str(c.n_pulses),
                    "" if c.jitter_pct is None or not np.isfinite(c.jitter_pct) else f"{c.jitter_pct:.3f}",
                    "" if c.coverage is None or not np.isfinite(c.coverage) else f"{c.coverage:.2f}",
                    c.note, ""]
            for col, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if col in (0, 1, 2, 3, 4):
                    it.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
                self.table.setItem(r, col, it)
        self.table.resizeColumnsToContents()
        self.spec_sel.blockSignals(True)
        self.spec_sel.clear()
        for s in res.spectra:
            self.spec_sel.addItem(s.label)
        self.spec_sel.blockSignals(False)
        self._draw_spectrum()
        self.tabs.setCurrentIndex(0)

    def _draw_spectrum(self, *_):
        self.plot.clear()
        if self.result is None or not self.result.spectra:
            return
        i = max(0, self.spec_sel.currentIndex())
        s = self.result.spectra[i]
        if s.kind == "bars":
            w = (s.x[1] - s.x[0]) if s.x.size > 1 else 1.0
            self.plot.addItem(pg.BarGraphItem(x=s.x, height=s.y, width=w, brush="#4f8cff", pen=None))
        elif s.kind == "scatter":
            ok = np.isfinite(s.y)
            self.plot.plot(s.x[ok], s.y[ok], pen=None, symbol="o", symbolSize=3, symbolPen=None,
                           symbolBrush="#4f8cff")
        else:
            self.plot.plot(s.x, s.y, pen=pg.mkPen("#4f8cff", width=1))
        if s.threshold is not None:
            self.plot.plot(s.x, s.threshold, pen=pg.mkPen("#e6194b", width=1, style=Qt.DashLine))
        self.plot.setLabel("bottom", s.xlabel)
        self.plot.setLabel("left", s.ylabel)
        self._mark_selected()

    def _mark_selected(self):
        if self.result is None:
            return
        for it in list(self.plot.items()):
            if isinstance(it, pg.InfiniteLine):
                self.plot.removeItem(it)
        spec = self.result.spectra[max(0, self.spec_sel.currentIndex())] if self.result.spectra else None
        if spec is None or spec.xlabel != "PRI (µs)":
            return
        for c in self._chosen():
            self.plot.addItem(pg.InfiniteLine(c.pri, angle=90, pen=pg.mkPen("#ffe119", width=1)))

    def _chosen(self):
        if self.result is None:
            return []
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        if not rows:
            return list(self.result.candidates)
        return [self.result.candidates[r] for r in rows if r < len(self.result.candidates)]

    # ------------------------------------------------------------- acciones
    def _create_layers(self):
        out = []
        for c in self._chosen():
            if c.indices.size == 0:
                continue
            out.append({"nombre": f"PRI_{c.pri:.2f}", "idx": self.src_idx[c.indices],
                        "nota": f"{self.result.algorithm}; PRI {c.pri:.4f} µs; jitter "
                                f"{c.jitter_pct if c.jitter_pct is not None else float('nan'):.2f} %; {c.note}",
                        "pri": c.pri})
        if not out:
            error_box(self, "PRI", "Los trenes seleccionados no tienen pulsos asignados")
            return
        self.createLayers.emit(out)

    def _select_pulses(self):
        parts = [self.src_idx[c.indices] for c in self._chosen() if c.indices.size]
        if parts:
            self.selectPulses.emit(np.unique(np.concatenate(parts)))

    def _to_classic(self):
        ch = self._chosen()
        if not ch:
            return
        pri_v = ch[0].pri
        i = self.alg.findData("clasico")
        self.alg.setCurrentIndex(i)
        self.set_param("pri", pri_v)
        self.set_param("tol_abs", max(0.01, round(pri_v * 0.01, 4)))

    def _assign_pattern(self):
        ch = [c for c in self._chosen() if c.indices.size]
        if not ch:
            error_box(self, "PRI", "No hay trenes con pulsos")
            return
        out = self.main.assign_pri_patterns(self.src_idx, ch, self.result.algorithm)
        self.log.appendPlainText("PRI precalculado asignado:\n" + "\n".join(
            f"  tipo {p['code']} · {p['pri_min']:.3f}–{p['pri_max']:.3f} µs · {p['count']} niveles · {n} pulsos"
            for p, n in out))

    def _raster(self):
        ch = self._chosen()
        if ch:
            self.openRaster.emit(float(ch[0].pri), self.src_idx)

    # ----------------------------------------------------------- comparativa
    def _fill_static_comparison(self):
        algs = pri.all_algorithms()
        cols = ["Método", "Descubre PRI", "Complejidad"] + [lab for _, lab in pri.RATING_KEYS] + ["Recomendado para"]
        t = self.cmp_static
        t.setColumnCount(len(cols))
        t.setRowCount(len(algs))
        t.setHorizontalHeaderLabels(cols)
        for r, a in enumerate(algs):
            i = a.info
            vals = [i.name, "sí" if i.discovers else "no", i.complexity]
            vals += [STAR * i.ratings.get(k, 0) for k, _ in pri.RATING_KEYS]
            vals.append(i.best_for)
            for c, v in enumerate(vals):
                it = QtWidgets.QTableWidgetItem(v)
                if c == 0:
                    it.setToolTip("Aporta:\n- " + "\n- ".join(i.gains) + "\n\nEmpeora:\n- " + "\n- ".join(i.losses))
                t.setItem(r, c, it)
        t.resizeColumnsToContents()
        t.horizontalHeader().setSectionResizeMode(len(cols) - 1, QtWidgets.QHeaderView.Stretch)

    @busy
    def compare_all(self):
        idx = self._source_indices()
        if idx.size < 4:
            error_box(self, "PRI", "No hay suficientes pulsos en los datos elegidos")
            return
        toa = self.main.prj.pdw.get("toa")[idx]
        rows = []
        for a in pri.all_algorithms():
            p = {}
            if a.info.key == "clasico":
                if self.alg.currentData() != "clasico":
                    rows.append((a.info.name, "-", "-", "-", "-", "necesita un PRI de partida"))
                    continue
                p = self.params()
            QtWidgets.QApplication.processEvents()
            try:
                r = a.run(toa, p)
            except Exception as e:  # noqa: BLE001
                rows.append((a.info.name, "-", "-", "-", "-", f"error: {e}"))
                continue
            pris = ", ".join(f"{c.pri:.2f}({c.n_pulses})" for c in r.candidates[:12])
            rows.append((a.info.name, f"{r.elapsed:.3f}", str(len(r.candidates)), str(r.explained),
                         f"{100 * r.explained / max(r.n_input, 1):.1f}", pris))
        self.cmp_run.setRowCount(len(rows))
        for i, row in enumerate(rows):
            for j, v in enumerate(row):
                self.cmp_run.setItem(i, j, QtWidgets.QTableWidgetItem(v))
        self.cmp_run.resizeColumnsToContents()
        self.tabs.setCurrentIndex(1)
        self.main.log(f"Comparativa de PRI sobre {self.source.currentText()} ({idx.size} pulsos)")
