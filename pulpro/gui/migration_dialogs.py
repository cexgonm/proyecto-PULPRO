"""Migración a NG-PDW: patrones PRI precalculados y conversión por lotes desde formatos antiguos."""
from __future__ import annotations

import os

import numpy as np
from PySide6 import QtCore, QtWidgets

from pulpro import pri
from pulpro.core.pri_patterns import PRI_TYPES, PriPatterns
from pulpro.io.formats import read_pulses, write_pulses
from pulpro.gui.widgets import busy, error_box

Qt = QtCore.Qt
DISCOVER = [a for a in pri.all_algorithms() if a.info.discovers]


def features(pdw) -> dict:
    return {k: (pdw.get(k) if pdw.has(k) else None) for k in ("pf", "aoa")}


def _split_gaps(values: np.ndarray, idx: np.ndarray, gap: float) -> list[np.ndarray]:
    """Parte ``idx`` en grupos separados por huecos > gap en ``values`` (ordenados)."""
    v = values[idx]
    ok = np.isfinite(v)
    if not ok.any():
        return [idx]
    order = np.argsort(v[ok])
    sv, si = v[ok][order], idx[ok][order]
    cuts = np.nonzero(np.diff(sv) > gap)[0] + 1
    return [np.sort(g) for g in np.split(si, cuts)]


def presplit(pdw, min_pulses: int = 20, gap_pf: float = 30.0) -> list[np.ndarray]:
    """Pre-separación grosera por grupos de PF (huecos > gap_pf MHz), como haría el operador antes del PRI.

    No se separa por AOA: en los receptores reales probados es demasiado ruidoso y rompe los trenes.
    """
    groups = [np.arange(len(pdw))]
    if pdw.has("pf"):
        groups = _split_gaps(np.asarray(pdw.get("pf"), float), groups[0], gap_pf)
    return [g for g in groups if g.size >= min_pulses]


def compute_auto(pdw, patterns: PriPatterns, method: str, only_free: bool = True, split: bool | None = None) -> int:
    """PRI automático con un método que descubre trenes y asignación de los patrones.

    ``split``: True = pre-separar por PF; False = captura entera; None = probar ambas y quedarse
    con la que asigna patrón a más pulsos.
    """
    toa_all = pdw.get("toa")
    alg = pri.get(method)

    def run(groups) -> PriPatterns:
        trial = PriPatterns(len(pdw))
        for g in groups:
            res = alg.run(toa_all[g])
            trial.assign_candidates(g, toa_all, res.candidates, f"auto {method}", features=features(pdw))
        return trial

    options = [True, False] if split is None else [split]
    best = None
    for opt in options:
        groups = presplit(pdw) if opt else [np.arange(len(pdw))]
        if opt and len(groups) <= 1 and len(options) > 1:
            continue
        trial = run(groups)
        if best is None or trial.n_assigned() > best.n_assigned():
            best = trial
    total = 0
    for g in best.groups():
        pat = dict(pri_min=g["pri_min"], pri_max=g["pri_max"], code=g["code"], count=g["niveles"])
        total += patterns.assign(g["idx"], pat, g["origen"], only_free=only_free)
    return total


# ============================================================ PATRONES PRI
class PriPatternDialog(QtWidgets.QDialog):
    """Ver, calcular y borrar el patrón PRI precalculado que se grabará en NG-PDW."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · PRI precalculado (NG-PDW)")
        self.resize(980, 560)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel(
            "Patrón PRI por pulso que se graba en el bloque PDW_PRI_PATTERN (0x0103) de los ficheros NG-PDW "
            "(y como variables pri_* en .mcm). Se obtiene de los trenes de la ventana de PRI, por capas o "
            "automáticamente."))
        self.table = QtWidgets.QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Origen", "Tipo", "Código", "PRI mín (µs)", "PRI máx (µs)", "Niveles",
                                              "Pulsos"])
        self.table.horizontalHeader().setSectionResizeMode(0, QtWidgets.QHeaderView.Stretch)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        v.addWidget(self.table, 1)
        self.lbl = QtWidgets.QLabel("")
        v.addWidget(self.lbl)
        h = QtWidgets.QHBoxLayout()
        self.only_free = QtWidgets.QCheckBox("Solo pulsos sin patrón")
        self.only_free.setChecked(True)
        h.addWidget(self.only_free)
        b = QtWidgets.QPushButton("Calcular por capas")
        b.setToolTip("Cada capa de usuario visible se trata como un emisor ya separado")
        b.clicked.connect(self.by_layers)
        h.addWidget(b)
        self.method = QtWidgets.QComboBox()
        for a in DISCOVER:
            self.method.addItem(a.info.name, a.info.key)
        self.method.setCurrentIndex(max(0, self.method.findData("hibrido")))
        h.addWidget(self.method)
        b = QtWidgets.QPushButton("Calcular automático (toda la captura)")
        b.clicked.connect(self.auto)
        h.addWidget(b)
        h.addStretch(1)
        for txt, fn in (("Seleccionar pulsos", self.select), ("Borrar filas elegidas", self.clear_rows),
                        ("Borrar todo", self.clear_all)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        v.addLayout(h)
        self.refresh()

    @property
    def pp(self) -> PriPatterns:
        return self.main.prj.pri_patterns

    def refresh(self):
        self.groups = self.pp.groups()
        self.table.setRowCount(len(self.groups))
        for r, g in enumerate(self.groups):
            vals = [g["origen"], g["tipo"], str(g["code"]), f"{g['pri_min']:.3f}", f"{g['pri_max']:.3f}",
                    str(g["niveles"]), str(len(g["idx"]))]
            for c, val in enumerate(vals):
                self.table.setItem(r, c, QtWidgets.QTableWidgetItem(val))
        n = len(self.main.prj.pdw)
        k = self.pp.n_assigned()
        self.lbl.setText(f"{k} de {n} pulsos con patrón PRI ({100 * k / max(n, 1):.1f} %).   Códigos: "
                         + ", ".join(f"{c} {t}" for c, t in PRI_TYPES.items()))

    @busy
    def by_layers(self):
        ws = self.main.prj.ws
        ids = [l.id for l in ws.user_layers() if l.visible and not l.frozen]
        if not ids:
            error_box(self, "PRI precalculado", "No hay capas de usuario visibles")
            return
        out = self.pp.assign_layers(self.main.prj, ids, only_free=self.only_free.isChecked())
        self.main.log("PRI precalculado por capas: " + "; ".join(
            f"{nm}: {PRI_TYPES[p['code']]} {p['pri_min']:.2f}–{p['pri_max']:.2f} µs ({k} pulsos)" for nm, p, k in out))
        self.refresh()

    @busy
    def auto(self):
        k = compute_auto(self.main.prj.pdw, self.pp, self.method.currentData(), self.only_free.isChecked())
        self.main.log(f"PRI precalculado automático ({self.method.currentText()}): {k} pulsos asignados")
        self.refresh()

    def _rows(self):
        return sorted({i.row() for i in self.table.selectedIndexes()})

    def select(self):
        rows = self._rows() or range(len(self.groups))
        parts = [self.groups[r]["idx"] for r in rows]
        if parts:
            self.main.set_selection(np.unique(np.concatenate(parts)))

    def clear_rows(self):
        for r in self._rows():
            self.pp.clear(self.groups[r]["idx"])
        self.refresh()

    def clear_all(self):
        if QtWidgets.QMessageBox.question(self, "PRI precalculado", "¿Borrar todos los patrones PRI?") \
                == QtWidgets.QMessageBox.Yes:
            self.pp.clear()
            self.refresh()


def ask_pri_on_save(main, idx: np.ndarray, ng: bool) -> dict | None | bool:
    """Pregunta qué PRI precalculado incluir al grabar.

    Devuelve los arrays, {} (sin PRI), None (no hay nada que preguntar) o False (cancelar).
    """
    pp: PriPatterns = main.prj.pri_patterns
    idx = np.asarray(idx, dtype=np.int64)
    n_have = int(np.count_nonzero(pp.assigned[idx]))
    layers = [l for l in main.prj.ws.user_layers() if l.visible and not l.frozen]
    if not ng and n_have == 0:
        return None
    box = QtWidgets.QMessageBox(main)
    box.setWindowTitle("PRI precalculado")
    box.setIcon(QtWidgets.QMessageBox.Question)
    box.setText(f"{n_have} de {idx.size} pulsos tienen patrón PRI precalculado.\n\n"
                "¿Qué PRI se graba en el fichero (bloque PDW_PRI_PATTERN en NG-PDW, variables pri_* en .mcm)?")
    b_have = box.addButton("Los asignados", QtWidgets.QMessageBox.AcceptRole) if n_have else None
    b_layers = box.addButton("Calcular por capas los que faltan", QtWidgets.QMessageBox.AcceptRole) if layers else None
    b_auto = box.addButton("Calcular automático los que faltan", QtWidgets.QMessageBox.AcceptRole)
    b_none = box.addButton("Sin PRI", QtWidgets.QMessageBox.RejectRole)
    box.addButton("Cancelar", QtWidgets.QMessageBox.DestructiveRole)
    box.setDefaultButton(b_have or b_layers or b_auto)
    box.exec()
    clicked = box.clickedButton()
    if clicked is b_none:
        return {}                                   # explícitamente sin PRI (ni siquiera el del fichero)
    if clicked is b_have:
        return pp.arrays()
    if clicked is b_layers:
        out = pp.assign_layers(main.prj, [l.id for l in layers], only_free=True)
        main.log("PRI precalculado por capas al grabar: " + ", ".join(f"{nm} {PRI_TYPES[p['code']]}" for nm, p, _ in out))
        return pp.arrays()
    if clicked is b_auto:
        k = compute_auto(main.prj.pdw, pp, "hibrido", only_free=True)
        main.log(f"PRI precalculado automático al grabar: {k} pulsos")
        return pp.arrays()
    return False


# ======================================================= CONVERSIÓN POR LOTES
class ConvertDialog(QtWidgets.QDialog):
    """Convierte ficheros antiguos (.mcm, .gpf 1.0/2.0) a NG-PDW, opcionalmente con PRI precalculado."""

    def __init__(self, main, parent=None):
        super().__init__(parent)
        self.main = main
        self.setWindowTitle("PULPRO · Convertir a NG-PDW")
        self.resize(900, 600)
        v = QtWidgets.QVBoxLayout(self)
        v.addWidget(QtWidgets.QLabel("Convierte capturas en formatos antiguos (SITRADISER .mcm, GPF 1.0 / 2.0, "
                                     "INDRA SCAN/SCATER/Aldebarán/ALR-400) al formato NG-PDW. Los originales no se "
                                     "modifican."))
        self.files = QtWidgets.QListWidget()
        self.files.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        v.addWidget(self.files, 1)
        h = QtWidgets.QHBoxLayout()
        for txt, fn in (("Añadir ficheros…", self.add_files), ("Añadir carpeta…", self.add_folder),
                        ("Quitar", self.remove)):
            b = QtWidgets.QPushButton(txt)
            b.clicked.connect(fn)
            h.addWidget(b)
        h.addStretch(1)
        v.addLayout(h)
        f = QtWidgets.QFormLayout()
        od = QtWidgets.QHBoxLayout()
        self.out_dir = QtWidgets.QLineEdit()
        self.out_dir.setPlaceholderText("(la misma carpeta de cada fichero)")
        od.addWidget(self.out_dir, 1)
        b = QtWidgets.QPushButton("…")
        b.clicked.connect(self.choose_out)
        od.addWidget(b)
        f.addRow("Carpeta de salida:", od)
        self.profile = QtWidgets.QComboBox()
        self.profile.addItems(["B (PDW_CORE + PDW_EXTENDED)", "A (solo PDW_CORE)", "C (máxima fidelidad)"])
        f.addRow("Perfil NG-PDW:", self.profile)
        ph = QtWidgets.QHBoxLayout()
        self.calc = QtWidgets.QCheckBox("Calcular el PRI precalculado con")
        self.calc.setChecked(True)
        ph.addWidget(self.calc)
        self.method = QtWidgets.QComboBox()
        for a in DISCOVER:
            self.method.addItem(a.info.name, a.info.key)
        self.method.setCurrentIndex(max(0, self.method.findData("hibrido")))
        ph.addWidget(self.method, 1)
        f.addRow("PRI:", ph)
        self.with_sig = QtWidgets.QComboBox()
        self.with_sig.addItem("En un fichero aparte (.ngiq) junto al NG-PDW", "externo")
        self.with_sig.addItem("Dentro del propio NG-PDW", "interno")
        self.with_sig.addItem("No incluir la señal", "")
        self.with_sig.setToolTip("Cuando el .mcm tiene captura asociada (LeCroy, Tektronix, PDA), se guardan los "
                                 "segmentos I/Q y AM que contienen los pulsos")
        f.addRow("Señal I/Q y AM:", self.with_sig)
        self.overwrite = QtWidgets.QCheckBox("Sobrescribir si ya existe el .ngpdw")
        f.addRow("", self.overwrite)
        v.addLayout(f)
        self.log = QtWidgets.QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumHeight(160)
        v.addWidget(self.log)
        bb = QtWidgets.QDialogButtonBox()
        self.b_run = bb.addButton("Convertir", QtWidgets.QDialogButtonBox.AcceptRole)
        bb.addButton("Cerrar", QtWidgets.QDialogButtonBox.RejectRole)
        self.b_run.clicked.connect(self.run)
        bb.rejected.connect(self.reject)
        v.addWidget(bb)

    def add_paths(self, paths):
        have = {self.files.item(i).text() for i in range(self.files.count())}
        from pulpro.io.formats import detect
        for p in paths:
            if p in have or os.path.splitext(p)[1].lower() in (".ngpdw", ".pulpro", ".layer", ".csv", ".txt"):
                continue
            try:
                kind = detect(p)
            except OSError:
                continue
            if kind in ("mcm", "gpf", "nscan", "aldebaran") and (kind != "mcm" or os.path.splitext(p)[1].lower()
                                                                  in (".mcm", ".mat")):
                self.files.addItem(p)

    def add_files(self):
        paths, _ = QtWidgets.QFileDialog.getOpenFileNames(self, "Ficheros a convertir", self.main._dir(),
                                                          "Formatos antiguos (*.mcm *.mat *.gpf *.nscan *.pscan "
                                                          "*.ald);;Todos (*)")
        self.add_paths(paths)

    def add_folder(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta con capturas", self.main._dir())
        if d:
            self.add_paths(sorted(os.path.join(r, f) for r, _, fs in os.walk(d) for f in fs))

    def remove(self):
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))

    def choose_out(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "Carpeta de salida", self.main._dir())
        if d:
            self.out_dir.setText(d)

    def convert_one(self, src: str) -> str:
        pdw = read_pulses(src)
        pri_arr = None
        txt = ""
        if self.calc.isChecked():
            pp = PriPatterns(len(pdw))
            pp.load_from_pdw(pdw)
            k = compute_auto(pdw, pp, self.method.currentData(), only_free=True)
            pri_arr = pp.arrays()
            txt = f", PRI en {pp.n_assigned()} pulsos ({len(pp.groups())} patrones)" if k or pri_arr is not None else ", sin trenes PRI"
        folder = self.out_dir.text().strip() or os.path.dirname(src)
        dst = os.path.join(folder, os.path.splitext(os.path.basename(src))[0] + ".ngpdw")
        if os.path.exists(dst) and not self.overwrite.isChecked():
            return f"OMITIDO (ya existe) {dst}"
        prof = ["", "-A", "-C"][self.profile.currentIndex()]
        sig = None
        mode = self.with_sig.currentData()
        if mode and prof != "-A":
            from pulpro.io.signal import SignalFile, signal_for_mcm
            sp = signal_for_mcm(pdw)
            if sp:
                try:
                    sig = SignalFile(sp)
                    txt += f", con señal {sig.fmt} " + ("en .ngiq aparte" if mode == "externo" else "dentro")
                except Exception:  # noqa: BLE001
                    sig = None
        write_pulses(dst, pdw, fmt=".ngpdw" + prof, pri=pri_arr, signal=sig, signal_mode=mode or "interno")
        return f"OK {os.path.basename(src)} → {dst}: {len(pdw)} pulsos ({pdw.info.get('formato', 'mcm')}){txt}"

    def run(self):
        n = self.files.count()
        if n == 0:
            return
        prog = QtWidgets.QProgressDialog("Convirtiendo…", "Abortar", 0, n, self)
        prog.setWindowModality(Qt.WindowModal)
        prog.setMinimumDuration(0)
        ok = 0
        for i in range(n):
            if prog.wasCanceled():
                break
            src = self.files.item(i).text()
            prog.setLabelText(os.path.basename(src))
            prog.setValue(i)
            QtWidgets.QApplication.processEvents()
            try:
                msg = self.convert_one(src)
                ok += msg.startswith("OK")
            except Exception as e:  # noqa: BLE001
                msg = f"ERROR {os.path.basename(src)}: {e}"
            self.log.appendPlainText(msg)
            self.main.log("Conversión NG-PDW: " + msg)
        prog.setValue(n)
        self.log.appendPlainText(f"— {ok} de {n} ficheros convertidos")
