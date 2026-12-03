"""Ventana principal de PULPRO: editor de ficheros de pulsos (Análisis Radar)."""
from __future__ import annotations

import os
import sys
import traceback
from datetime import datetime

import numpy as np
from PySide6 import QtCore, QtGui, QtWidgets

from pulpro import APP_TITLE, VERSION_TEXT
from pulpro.core.explorer import MODE_TYPES
from pulpro.core.layers import LayerError
from pulpro.core.pdw import LABELS, SHORT
from pulpro.core.project import LAYER_EXT, PROJECT_EXT, Project
from pulpro.gui.explorer_panel import ExplorerPanel
from pulpro.gui.layer_panel import LayerPanel
from pulpro.gui.plot_area import MAX_PLOTS, X_PARAMS, Y_PARAMS, PlotArea
from pulpro.gui.polar_view import PolarView
from pulpro.gui.ecm_dialogs import CoverPulseDialog, GroupsDialog, RgpoDialog
from pulpro.gui.result_dialogs import InterpulseDialog, ReportDialog, ScanDialog
from pulpro.gui.view_dialogs import ClusterDialog, DensityDialog, SortDialog
from pulpro.gui.signal_dialogs import IntraDialog, SlopesDialog
from pulpro.gui import branding
from pulpro.gui.migration_dialogs import ConvertDialog, PriPatternDialog, ask_pri_on_save
from pulpro.gui.preproc_dialogs import INDRA_FILTER, CsvDialog, IndraIntraDialog, IqExportDialog, PreprocDialog
from pulpro.core.pri_patterns import PRI_TYPES
from pulpro.io.signal import SIGNAL_EXTS, SignalError, SignalFile, signal_for_mcm
from pulpro.gui.pri_dialog import PriDialog
from pulpro.gui.tools_dialogs import FilterDialog, HistogramDialog, RasterDialog, SplitDialog, TextDialog
from pulpro.gui.widgets import MODE_LASSO, MODE_NAV, MODE_RECT, busy, error_box
from pulpro.io.formats import OPEN_FILTER, SAVE_FILTERS, write_pulses

Qt = QtCore.Qt

# Funciones del "Análisis Radar" de SITRADISER pendientes de portar (fase 2).

# Grabación real que se abre con Archivo → Grabación de demostración y con --demo.
DEMO_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "resources", "demo",
                         "Tlemcen, Bousfer, Ghazaouet, Arzew 120s antena 121 grados.gpf")


class FloatWindow(QtWidgets.QMainWindow):
    """Ventana independiente (se puede llevar a otra pantalla y maximizar).

    Recibe las acciones con atajo de la ventana principal para que N, M, Esc,
    Ctrl+Z... funcionen también cuando el foco está en ella.
    """

    closed = QtCore.Signal()

    def __init__(self, title: str, key: str, main: "MainWindow"):
        super().__init__(None)
        self.setWindowTitle(title)
        self.key = key
        self.main = main
        self.resize(1200, 850)

    def show_restored(self):
        geo = self.main.settings.value(f"geom_{self.key}")
        if geo is not None:
            self.restoreGeometry(geo)
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, ev):
        self.main.settings.setValue(f"geom_{self.key}", self.saveGeometry())
        super().closeEvent(ev)
        self.closed.emit()


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(APP_TITLE)
        self.resize(1600, 960)
        self.prj: Project | None = None
        self.selection = np.empty(0, dtype=np.int64)
        self.settings = QtCore.QSettings("PULPRO", "PULPRO")
        import pulpro.io.continuous as _cont
        _cont.ASK_IQW = lambda path: ask_iqw_params(self, path)
        self._pri_dlg = None
        self._hist_dlg = None
        self._raster_dlg = None
        self._tools: dict[str, QtWidgets.QDialog] = {}
        self._signal: SignalFile | None = None

        self.plots = PlotArea()
        self.plots.regionSelected.connect(self.on_region)
        self.plots.hovered.connect(lambda s: self.coord.setText(s))
        self.plots.xRangeChanged.connect(self._on_xrange)
        self.start_page = branding.StartPage(self)
        self.setCentralWidget(self.start_page)
        self.setWindowIcon(branding.app_icon())
        self._plots_win: FloatWindow | None = None

        self.polar = PolarView()
        self.polar.regionSelected.connect(self.on_region)
        self._polar_win: FloatWindow | None = None

        self.layers = LayerPanel()
        self.layers.action.connect(self.on_layer_action)
        d1 = QtWidgets.QDockWidget("Capas (Layer Workspace)", self)
        d1.setObjectName("capas")
        d1.setWidget(self.layers)
        self.addDockWidget(Qt.LeftDockWidgetArea, d1)

        self.explorer = ExplorerPanel()
        self.explorer.action.connect(self.on_explorer_action)
        d2 = QtWidgets.QDockWidget("Signal Explorer (haces · modos · emisores)", self)
        d2.setObjectName("explorer")
        d2.setWidget(self.explorer)
        self.addDockWidget(Qt.RightDockWidgetArea, d2)

        bottom = QtWidgets.QTabWidget()
        self.sel_table = QtWidgets.QTableWidget(0, 7)
        self.sel_table.setHorizontalHeaderLabels(["Descriptor", "N", "Media", "Desv.", "Mediana", "Mín", "Máx"])
        self.sel_table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.Stretch)
        bottom.addTab(self.sel_table, "Selección")
        self.logw = QtWidgets.QPlainTextEdit()
        self.logw.setReadOnly(True)
        self.logw.setMaximumBlockCount(10000)
        bottom.addTab(self.logw, "Registro")
        d3 = QtWidgets.QDockWidget("Selección y registro", self)
        d3.setObjectName("abajo")
        d3.setWidget(bottom)
        self.addDockWidget(Qt.BottomDockWidgetArea, d3)
        self.resizeDocks([d1, d2], [400, 300], Qt.Horizontal)
        self.resizeDocks([d3], [170], Qt.Vertical)
        self.docks = [d1, d2, d3]

        self._build_actions()
        self.coord = QtWidgets.QLabel("")
        self.status_info = QtWidgets.QLabel("Abra un fichero de pulsos (.mcm, .gpf, .ngpdw) o un proyecto")
        self.statusBar().addWidget(self.status_info, 1)
        self.statusBar().addPermanentWidget(self.coord)
        self.statusBar().addPermanentWidget(branding.company_logos(16, 6))
        self.start_page.set_recent(self._recent())
        self._enable(False)
        st = self.settings.value("geometry")
        if st is not None:
            self.restoreGeometry(st)

    # ================================================================ acciones
    def _act(self, text, slot, shortcut=None, tip=None, checkable=False):
        a = QtGui.QAction(text, self)
        if shortcut:
            a.setShortcut(QtGui.QKeySequence(shortcut))
        if tip:
            a.setToolTip(tip)
            a.setStatusTip(tip)
        a.setCheckable(checkable)
        if slot:
            a.triggered.connect(slot)
        return a

    def _build_actions(self):
        mb = self.menuBar()
        # ---------------------------------------------------------- Archivo
        m = mb.addMenu("&Archivo")
        self.a_open = self._act("Abrir fichero de pulsos…", self.open_mcm, "Ctrl+O",
                                "SITRADISER (.mcm), GPF 1.0 / 2.0, NG-PDW o INDRA (SCAN, SCATER, Aldebarán, "
                                "ALR-400); el formato se reconoce por el contenido")
        self.a_openp = self._act("Abrir proyecto (.pulpro)…", self.open_project, "Ctrl+Shift+O")
        self.a_save = self._act("Guardar proyecto", self.save_project, "Ctrl+S")
        self.a_saveas = self._act("Guardar proyecto como…", lambda: self.save_project(as_new=True))
        self.a_demo = self._act("Grabación de demostración", self.open_demo,
                                tip="Grabación real de 120 s (GPF): Tlemcen, Bousfer, Ghazaouet y Arzew, antena a 121°")
        self.a_synth = self._act("Escenario sintético (verdad conocida)", self.open_synthetic,
                                 tip="Cuatro radares entrelazados con giro de antena (stagger y agilidad), 20 s")
        self.a_exp_sel = self._act("Grabar selección (.mcm / NG-PDW)…", self.export_selection_mcm,
                                  tip="Graba la selección (o toda la captura) en .mcm o en NG-PDW")
        m.addActions([self.a_open, self.a_openp, self.a_demo, self.a_synth])
        m.addSeparator()
        m.addActions([self.a_save, self.a_saveas])
        m.addSeparator()
        m.addAction(self.a_exp_sel)
        self.a_csv = self._act("Exportar pulsos a CSV…", self.export_csv, None,
                               "Selección, capa actual o toda la captura en texto CSV (Excel, MATLAB…)")
        m.addAction(self.a_csv)
        m.addAction(self._act("Exportar señal I/Q (WAV, SigMF, binario, R&S)…", self.export_iq, None,
                              "Señal continua para generadores a partir de los segmentos grabados o simulados"))
        m.addAction(self._act("Importar capa (.layer)…", lambda: self.on_layer_action("importar_layer")))
        m.addSeparator()
        m.addAction(self._act("Convertir ficheros a NG-PDW…", lambda: ConvertDialog(self, self).exec(), None,
                              "Migra capturas .mcm y .gpf al formato NG-PDW, con PRI precalculado"))
        m.addSeparator()
        m.addAction(self._act("Salir", self.close, "Ctrl+Q"))
        # ------------------------------------------------------ Preprocesado
        m = mb.addMenu("&Preprocesado")
        m.addAction(self._act("Señal digitalizada (LeCroy, Tektronix, PDA)…", self.open_preproc, None,
                              "Extrae los PDW de una captura segmentada AM/FM y genera el índice .mcm o un "
                              "NG-PDW con la señal (apppreprocesado, PrepLcry)"))
        m.addAction(self._act("Ficheros de pulsos INDRA (SCAN, SCATER, Aldebarán, ALR-400)…",
                              lambda: self.open_mcm(filter_=INDRA_FILTER), None,
                              "Se reconocen por el contenido: .nscan, .pscan, .ald o ficheros sin extensión"))
        m.addAction(self._act("Muestras intrapulso INDRA…", lambda: IndraIntraDialog(self, self).show(), None,
                              "Ficheros INDRA de clase «muestras intrapulso» (scater_intra)"))
        m.addSeparator()
        m.addAction(self._act("Convertir ficheros a NG-PDW…", lambda: ConvertDialog(self, self).exec()))
        m.addAction(self._act("Exportar pulsos a CSV…", self.export_csv))
        m.addAction(self._act("Exportar señal I/Q (WAV, SigMF, binario, R&S)…", self.export_iq))
        # -------------------------------------------------------- Simulación
        m = mb.addMenu("Si&mulación")
        m.addAction(self._act("Simulador inter + intrapulso (escenarios)…", self.open_sim, None,
                              "Varios emisores (PRI, PW, PF, scan, modulación intrapulso), receptor, I/Q segmentada "
                              "y escritura por bloques en NG-PDW, CSV o .mcm, con la verdad de cada pulso "
                              "(sustituye a simula/appsim y siminterintra)"))
        m.addAction(self._act("Simulador intrapulso…", self.open_intra_sim, None,
                              "Genera un pulso con su modulación (CW, chirp, Costas, Barker, Frank, Px, Huffman), "
                              "SNR y desintonía, y lo analiza (appsimintra)"))
        m.addAction(self._act("Simulador de scan de antena…", self.open_scan_sim, None,
                              "Cinemática del scan y nivel recibido; tren de pulsos para el análisis de scan y "
                              "prueba del clasificador por kurtosis (appsimscan)"))
        m.addSeparator()
        m.addAction(self._act("Capas desde la verdad de simulación", self.truth_layers, None,
                              "Una capa por emisor con los pulsos que generó (para evaluar el desentrelazado)"))
        # ------------------------------------------------------------ Edición
        m = mb.addMenu("&Edición")
        self.a_undo = self._act("Deshacer", self.undo, "Ctrl+Z")
        self.a_redo = self._act("Rehacer", self.redo, "Ctrl+Y")
        m.addActions([self.a_undo, self.a_redo])
        m.addSeparator()
        self.mode_group = QtGui.QActionGroup(self)
        self.a_nav = self._act("Navegar (zoom/desplazar)", lambda: self.set_mode(MODE_NAV), "1", checkable=True)
        self.a_rect = self._act("Seleccionar con rectángulo", lambda: self.set_mode(MODE_RECT), "2", checkable=True)
        self.a_lasso = self._act("Seleccionar con lazo", lambda: self.set_mode(MODE_LASSO), "3", checkable=True)
        for a in (self.a_nav, self.a_rect, self.a_lasso):
            self.mode_group.addAction(a)
            m.addAction(a)
        self.a_rect.setChecked(True)
        m.addSeparator()
        self.a_newsel = self._act("Nueva capa desde selección", lambda: self.on_layer_action("desde_sel"), "N",
                                  "Crea una capa estática con los PDWs seleccionados")
        self.a_add = self._act("Añadir selección a la capa actual", self.sel_add, "A")
        self.a_rem = self._act("Quitar selección de la capa actual", self.sel_remove, "R")
        self.a_mov = self._act("Mover selección a la capa actual", self.sel_move, "M",
                               "Los PDWs salen de las demás capas estáticas y pasan a la actual")
        self.a_clear = self._act("Desmarcar todo", lambda: self.set_selection(np.empty(0, dtype=np.int64)), "Esc")
        self.a_inv = self._act("Invertir selección (en capas visibles)", self.sel_invert, "I")
        self.a_selcur = self._act("Seleccionar la capa actual", lambda: self.on_layer_action("seleccionar_capa_actual"), "S")
        m.addActions([self.a_newsel, self.a_add, self.a_rem, self.a_mov, self.a_clear, self.a_inv, self.a_selcur])
        # -------------------------------------------------------------- Ver
        m = mb.addMenu("&Ver")
        m.addAction(self._act("Ver todo", lambda: self.plots.view_all(), "Home"))
        for d in self.docks:
            m.addAction(d.toggleViewAction())
        # --------------------------------------------------------- Análisis
        m = mb.addMenu("A&nálisis")
        self.a_pri = self._act("Cálculo de PRI…", self.open_pri, "Ctrl+P",
                               "Clásico, SDIF, CDIF, PRI Transform, DFT, streaming e híbrido")
        self.a_hist = self._act("Histogramas…", self.open_hist, "Ctrl+H")
        self.a_raster = self._act("Raster TOA módulo PRI…", lambda: self.open_raster(None, None), "Ctrl+R")
        self.a_filter = self._act("Capa por filtro…", lambda: self.on_layer_action("filtro"), "Ctrl+F")
        m.addActions([self.a_pri, self.a_hist, self.a_raster, self.a_filter])
        m.addSeparator()
        self.a_auto = self._act("Automático e interpulso…", lambda: self.open_tool(InterpulseDialog), "Ctrl+Shift+I",
                                "Tipo y niveles de PRI, PW y PF; grupos PPG/PGRI; scan (appresul/appinter)")
        self.a_scan = self._act("Scan…", lambda: self.open_tool(ScanDialog), "Ctrl+Shift+S",
                                "Haces, periodo y tipo de exploración, ancho de haz (appscan)")
        self.a_report = self._act("Resultados / informe…", self.open_report, "Ctrl+Shift+R",
                                  "Informe con capas, entidades y resultados guardados (appword)")
        m.addActions([self.a_auto, self.a_scan])
        m.addSeparator()
        self.a_intra = self._act("Intrapulso…", lambda: self.open_tool(IntraDialog), "Ctrl+Shift+T",
                                 "Modulación intrapulso desde la señal I/Q: CW, Barker, chirp... (appintra)")
        self.a_slopes = self._act("Forma de pulso / pendientes…", lambda: self.open_tool(SlopesDialog), None,
                                  "Tiempos y pendientes de subida y bajada desde la señal AM (appendnt)")
        self.a_sigfile = self._act("Fichero de señal bruta…", lambda: self.signal_file(force_dialog=True), None,
                                   "Asocia la captura AM/FM/I/Q (Tektronix, PDA, LeCroy) a los PDWs")
        m.addActions([self.a_intra, self.a_slopes, self.a_sigfile])
        m.addSeparator()
        self.a_pripat = self._act("PRI precalculado (NG-PDW)…", self.open_pri_patterns, None,
                                  "Patrón PRI por pulso que se graba en el bloque PDW_PRI_PATTERN de NG-PDW")
        m.addAction(self.a_pripat)
        m.addSeparator()
        m.addAction(self.a_report)
        # ----------------------------------------------- Análisis señales LPI
        # En SITRADISER era «Análisis de señal continua» (appmain: simulador_cw / analisis_cw)
        m = mb.addMenu("Análisis señales &LPI")
        m.addAction(self._act("Simulador CW…", self.open_cw_sim, None,
                              "Onda continua: tono, AM, FM/FMCW/FSK, PM/BPSK y banda lateral, por bloques (appsimcw)"))
        m.addAction(self._act("Análisis CW…", self.open_cw, None,
                              "Grabaciones continuas (.cnt, WAV, SigMF, R&S .iq.tar/.iqw/.wv): espectro, amplitud, "
                              "frecuencia y fase instantáneas, trunking, parámetros automáticos (appcontinuo) y "
                              "extracción de descriptores NG-CDW"))
        m.addAction(self._act("Visor NG-CDW…", self.open_cdw, None,
                              "Descriptores de señales continuas y LPI (NG-CDW): ley tiempo-frecuencia de los chirps, "
                              "parámetros, tabla de eventos y comparación con la verdad de simulación"))
        # ------------------------------------------------------ Herramientas
        m = mb.addMenu("&Herramientas")
        self.a_grp = self._act("Análisis grupal…", lambda: self.open_tool(GroupsDialog), "Ctrl+Shift+G",
                               "Grupos de pulsos, codificación, PPG/PGRI y extracción (appgrp)")
        m.addAction(self.a_grp)
        # -------------------------------------------------------------- ECM
        m = mb.addMenu("&ECM")
        self.a_rgpo = self._act("Análisis RGPO…", lambda: self.open_tool(RgpoDialog), None,
                                "Range Gate Pull-Off: aceleración, velocidad y distancia (appecm)")
        self.a_cvp = self._act("Cover pulse…", lambda: self.open_tool(CoverPulseDialog), None,
                               "Pulsos de cubierta frente a amenaza por umbral de PW (appcoverpulse)")
        m.addActions([self.a_rgpo, self.a_cvp])
        # -------------------------------------------------------- Visualizar
        m = mb.addMenu("&Visualizar")
        self.a_float = self._act("Gráficas en ventana flotante", None, "Ctrl+Shift+F",
                                 "Saca las gráficas a una ventana independiente (p. ej. a otra pantalla)",
                                 checkable=True)
        self.a_float.toggled.connect(self.toggle_float_plots)
        self.a_polar = self._act("Polar AOA – amplitud…", self.open_polar, "Ctrl+Shift+P",
                                 "Ángulo = AOA, radio = PA (u otro descriptor), con los colores de las capas")
        m.addActions([self.a_float, self.a_polar])
        m.addSeparator()
        self.a_dens = self._act("Densidad…", lambda: self.open_tool(DensityDialog), None,
                                "Nº de pulsos por intervalo de tiempo, por capas (appdens)")
        self.a_ord = self._act("Ordenación…", lambda: self.open_tool(SortDialog), None,
                               "Valores ordenados de un descriptor: las mesetas son modos (apporden)")
        self.a_clu = self._act("Clustering 2D/3D…", lambda: self.open_tool(ClusterDialog), None,
                               "Máximo del histograma bidimensional PW-PA / PW-PF (appclust)")
        m.addActions([self.a_dens, self.a_ord, self.a_clu])
        mh = mb.addMenu("Ay&uda")
        mh.addAction(self._act("Acerca de PULPRO", self.about))
        mh.addAction(self._act("Atajos de teclado", self.shortcuts_help))

        # ---------------------------------------------------------- barras
        tb = self.addToolBar("Archivo")
        tb.setObjectName("tb_archivo")
        tb.addActions([self.a_open, self.a_openp, self.a_save])
        tb.addSeparator()
        tb.addActions([self.a_undo, self.a_redo])
        tb.addSeparator()
        tb.addActions([self.a_nav, self.a_rect, self.a_lasso])
        tb.addSeparator()
        tb.addActions([self.a_newsel, self.a_add, self.a_rem, self.a_mov, self.a_clear])
        tb.addSeparator()
        tb.addActions([self.a_pri, self.a_hist, self.a_raster, self.a_filter])
        tb.addSeparator()
        tb.addActions([self.a_polar, self.a_float])

        tb2 = QtWidgets.QToolBar("Representación")
        tb2.setObjectName("tb_repr")
        self.addToolBarBreak()
        self.addToolBar(tb2)
        tb2.addWidget(QtWidgets.QLabel(" Eje X: "))
        self.x_combo = QtWidgets.QComboBox()
        self.x_combo.currentIndexChanged.connect(self._apply_axes)
        tb2.addWidget(self.x_combo)
        tb2.addWidget(QtWidgets.QLabel("   Gráficas (eje Y, máx. 6): "))
        self.y_buttons: dict[str, QtWidgets.QToolButton] = {}
        for p in Y_PARAMS:
            b = QtWidgets.QToolButton()
            b.setText(SHORT[p])
            b.setCheckable(True)
            b.setToolTip(LABELS[p])
            b.toggled.connect(lambda on, p=p: self._on_y_toggle(p, on))
            tb2.addWidget(b)
            self.y_buttons[p] = b
        tb2.addSeparator()
        self.local_dtoa = QtWidgets.QCheckBox("DTOA dentro de cada capa")
        self.local_dtoa.setToolTip("Calcula la DTOA entre los pulsos de cada capa (muestra su PRI) "
                                   "en lugar de entre pulsos consecutivos de la captura")
        self.local_dtoa.toggled.connect(self._apply_axes)
        tb2.addWidget(self.local_dtoa)
        tb2.addSeparator()
        tb2.addWidget(QtWidgets.QLabel(" Tamaño de punto: "))
        self.size_slider = QtWidgets.QSlider(Qt.Horizontal)
        self.size_slider.setRange(3, 30)
        self.size_slider.setValue(10)
        self.size_slider.setFixedWidth(110)
        self.size_slider.valueChanged.connect(self._on_size)
        tb2.addWidget(self.size_slider)
        self._y_order: list[str] = ["dtoa"]

    def _enable(self, on: bool):
        for a in (self.a_save, self.a_saveas, self.a_exp_sel, self.a_newsel, self.a_add, self.a_rem,
                  self.a_mov, self.a_clear, self.a_inv, self.a_selcur, self.a_pri, self.a_hist,
                  self.a_raster, self.a_filter, self.a_undo, self.a_redo, self.a_polar, self.a_auto,
                  self.a_scan, self.a_report, self.a_grp, self.a_rgpo, self.a_cvp, self.a_dens, self.a_ord,
                  self.a_clu, self.a_intra, self.a_slopes, self.a_sigfile, self.a_pripat):
            a.setEnabled(on)
        self.layers.setEnabled(on)
        self.explorer.setEnabled(on)

    # ================================================================ ficheros
    def _dir(self) -> str:
        return self.settings.value("last_dir", os.path.expanduser("~"))

    def _remember(self, path: str) -> None:
        self.settings.setValue("last_dir", os.path.dirname(os.path.abspath(path)))

    def _confirm_discard(self) -> bool:
        if self.prj is None or not self.prj.ws.can_undo():
            return True
        r = QtWidgets.QMessageBox.question(self, "PULPRO", "¿Guardar el proyecto actual antes de continuar?",
                                           QtWidgets.QMessageBox.Save | QtWidgets.QMessageBox.Discard
                                           | QtWidgets.QMessageBox.Cancel)
        if r == QtWidgets.QMessageBox.Cancel:
            return False
        if r == QtWidgets.QMessageBox.Save:
            return self.save_project()
        return True

    @busy
    def load_project_obj(self, prj: Project, label: str):
        for d in self._tools.values():
            d.close()
            d.deleteLater()
        self._tools.clear()
        self._signal = None
        self.prj = prj
        self.selection = np.empty(0, dtype=np.int64)
        if self.centralWidget() is self.start_page:
            self.takeCentralWidget()
            self.start_page.hide()
            self.setCentralWidget(self.plots)
            self.plots.show()
            if str(self.settings.value("plots_floating", "false")).lower() == "true":
                QtCore.QTimer.singleShot(0, lambda: self.a_float.setChecked(True))
        prj.ws.subscribe(self.on_ws_changed)
        prj.explorer.subscribe(self.explorer.refresh)
        avail = prj.pdw.available()
        self.x_combo.blockSignals(True)
        self.x_combo.clear()
        for p in X_PARAMS:
            if p in avail:
                self.x_combo.addItem(LABELS[p], p)
        self.x_combo.blockSignals(False)
        for p, b in self.y_buttons.items():
            b.blockSignals(True)
            b.setEnabled(p in avail)
            if p == "mop":
                b.setToolTip("MOP, modulación intrapulso: " + (
                    "derivada de TTC (floor(ttc/10))" if prj.pdw.mop_derived else
                    "leída del fichero" if p in avail else "el fichero no trae MOP ni TTC"))
            b.setChecked(False)
            b.blockSignals(False)
        default = [p for p in ("dtoa", "pa", "pw", "pf") if p in avail]
        self._y_order = default
        for p in default:
            self.y_buttons[p].blockSignals(True)
            self.y_buttons[p].setChecked(True)
            self.y_buttons[p].blockSignals(False)
        self.plots.set_project(prj, draw=False)              # configure() dibuja una sola vez
        self.plots.configure(x_param="toa", y_params=default, local_dtoa=self.local_dtoa.isChecked())
        self.plots.set_mode(self._mode())
        self.polar.set_project(prj)
        self.polar.set_mode(self._mode())
        self.layers.set_workspace(prj.ws)
        self.explorer.set_explorer(prj.explorer)
        self._enable(True)
        self._update_status()
        self.setWindowTitle(f"{APP_TITLE} — {label}")
        self.log(f"Abierto {label}: {len(prj.pdw)} PDWs; descriptores: "
                 + ", ".join(SHORT[p] for p in avail))
        if prj.pdw.info.get("_reordenado"):
            self.log("Aviso: los TOA del fichero no estaban ordenados; se han ordenado al leer.")

    def open_cw(self):
        from pulpro.gui.cw_dialogs import CwDialog
        CwDialog(self, self).show()

    def open_cdw(self, path: str | None = None):
        from pulpro.gui.cdw_dialogs import CdwViewer
        CdwViewer(self, self, path if isinstance(path, str) else None).show()

    def open_cw_sim(self):
        from pulpro.gui.cw_dialogs import CwSimDialog
        CwSimDialog(self, self).exec()

    def open_intra_sim(self):
        from pulpro.gui.simtools_dialogs import IntraSimDialog
        IntraSimDialog(self, self).show()

    def open_scan_sim(self):
        from pulpro.gui.simtools_dialogs import ScanSimDialog
        ScanSimDialog(self, self).show()

    def open_sim(self):
        from pulpro.gui.sim_dialogs import SimDialog
        SimDialog(self, self).show()

    def truth_layers(self):
        from pulpro.gui.sim_dialogs import truth_layers
        truth_layers(self)

    def open_preproc(self):
        PreprocDialog(self, self).show()

    def export_iq(self):
        if self.prj is None:
            return
        sig = self.signal_file(ask=True)
        if sig is not None:
            IqExportDialog(self, sig).exec()

    def export_csv(self):
        if self.prj is not None:
            CsvDialog(self).run()

    def open_mcm(self, path: str | None = None, filter_: str | None = None):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir fichero de pulsos", self._dir(),
                                                            filter_ or OPEN_FILTER)
        if not path:
            return
        if path.lower().endswith(".ngcdw"):                     # descriptores de señal continua: visor aparte
            self._remember(path)
            self.open_cdw(path)
            return
        try:
            prj = Project.from_file(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Abrir", e)
            return
        self._remember(path)
        self._add_recent(os.path.abspath(path))
        self.load_project_obj(prj, os.path.basename(path))
        fmt = prj.pdw.info.get("formato")
        if fmt:
            extra = ", ".join(f"{k}={v}" for k, v in prj.pdw.info.items()
                              if k in ("inicio_utc", "inicio", "serie", "receptor", "esm_id", "perfiles",
                                       "mensajes_crc_erroneo", "pulsos_con_modulacion", "sensor", "tipo_fichero",
                                       "fichero_original", "senal", "marcados", "vueltas_contador"))
            self.log(f"Formato {fmt}: {extra}")
        if os.path.isfile(os.path.splitext(path)[0] + ".escenario.json"):
            self.log("Fichero simulado: Simulación → Capas desde la verdad de simulación crea una capa por emisor")
        if prj.pri_patterns.n_assigned():
            self.log(f"El fichero trae PRI precalculado en {prj.pri_patterns.n_assigned()} pulsos "
                     "(Análisis → PRI precalculado)")

    def open_project(self, path: str | None = None):
        if not self._confirm_discard():
            return
        if not path:
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Abrir proyecto", self._dir(),
                                                            f"Proyecto PULPRO (*{PROJECT_EXT})")
        if not path:
            return
        try:
            prj = Project.load(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Abrir proyecto", e)
            return
        self._remember(path)
        self._add_recent(os.path.abspath(path))
        self.load_project_obj(prj, os.path.basename(path))

    def open_demo(self):
        """Grabación real incluida con PULPRO (resources/demo)."""
        if not self._confirm_discard():
            return
        try:
            prj = Project.from_file(DEMO_FILE)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Grabación de demostración", e)
            return
        self.load_project_obj(prj, os.path.basename(DEMO_FILE))
        self.log("Grabación de demostración: radares de banda S de Tlemcen, Bousfer, Ghazaouet y Arzew, "
                 "118 s (GPF 1.0, 9214 pulsos) con la antena del receptor a 121°. Se ven los giros de antena de cada radar.")

    def open_synthetic(self):
        if not self._confirm_discard():
            return
        from pulpro.sim.synthetic import scan_scenario
        pdw, _lab, ems = scan_scenario()
        self.load_project_obj(Project(pdw), "escenario sintético")
        self.log("Emisores simulados: " + "; ".join(
            f"{e.name} PRI {e.pri} µs, RF {e.rf} MHz, PW {e.pw} µs, ARP {e.scan_period / 1e6:g} s" for e in ems))

    def save_project(self, as_new: bool = False) -> bool:
        if self.prj is None:
            return False
        path = self.prj.path
        if as_new or not path:
            if self.prj.pdw.source in ("", "sintético"):
                error_box(self, "Guardar", "El escenario sintético no tiene fichero de captura: grabe primero "
                                            "los PDWs como .mcm (Archivo → Grabar selección) y ábralo.")
                return False
            base = os.path.splitext(self.prj.pdw.source)[0] + PROJECT_EXT
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Guardar proyecto", base,
                                                            f"Proyecto PULPRO (*{PROJECT_EXT})")
            if not path:
                return False
        try:
            self.prj.save(path)
        except Exception as e:  # noqa: BLE001
            error_box(self, "Guardar", e)
            return False
        self._remember(path)
        self.setWindowTitle(f"{APP_TITLE} — {os.path.basename(self.prj.path)}")
        self.log(f"Proyecto guardado en {self.prj.path}")
        return True

    def export_selection_mcm(self):
        if self.prj is None:
            return
        idx = self.selection if self.selection.size else self.prj.ws.indices(self.prj.ws.RAW_ID)
        self._write_mcm(idx, "seleccion")

    def _write_mcm(self, idx, suggested: str):
        if idx.size == 0:
            error_box(self, "Grabar", "No hay PDWs que grabar")
            return
        filters = list(SAVE_FILTERS)
        last = self.settings.value("formato_grabar", filters[0])
        path, flt = QtWidgets.QFileDialog.getSaveFileName(
            self, "Grabar PDWs", os.path.join(self._dir(), suggested), ";;".join(filters),
            last if last in filters else filters[0])
        if not path:
            return
        fmt = SAVE_FILTERS.get(flt, os.path.splitext(path)[1].lower())
        pri_arr = ask_pri_on_save(self, idx, ng=fmt.startswith(".ngpdw"))
        if pri_arr is False:
            return
        sig, mode = None, "interno"
        if fmt.startswith(".ngpdw") and not fmt.endswith("-A"):
            sig = self.signal_file(ask=False)
            if sig is not None:
                from pulpro.gui.widgets import ask_signal_mode
                mode = ask_signal_mode(self, sig)
                if mode is False:
                    return
                if mode is None:
                    sig = None
        try:
            path = write_pulses(path, self.prj.pdw, idx, fmt, pri=pri_arr, signal=sig, signal_mode=mode or "interno")
        except Exception as e:  # noqa: BLE001
            error_box(self, "Grabar", e)
            return
        self.settings.setValue("formato_grabar", flt)
        self._remember(path)
        npri = int(np.count_nonzero(np.asarray(pri_arr["pri_tipo"])[idx] >= 0)) if pri_arr else 0
        self.log(f"Grabados {idx.size} PDWs en {path} ({flt})" + (f", con PRI precalculado en {npri}" if npri else ""))

    # ============================================================ representación
    def _mode(self) -> str:
        if self.a_nav.isChecked():
            return MODE_NAV
        if self.a_lasso.isChecked():
            return MODE_LASSO
        return MODE_RECT

    def set_mode(self, mode: str):
        self.plots.set_mode(mode)
        self.polar.set_mode(mode)

    def _on_y_toggle(self, p: str, on: bool):
        if on and p not in self._y_order:
            if len(self._y_order) >= MAX_PLOTS:
                b = self.y_buttons[p]
                b.blockSignals(True)
                b.setChecked(False)
                b.blockSignals(False)
                self.statusBar().showMessage("Máximo 6 gráficas a la vez", 4000)
                return
            self._y_order.append(p)
        elif not on and p in self._y_order:
            if len(self._y_order) == 1:
                b = self.y_buttons[p]
                b.blockSignals(True)
                b.setChecked(True)
                b.blockSignals(False)
                return
            self._y_order.remove(p)
        order = [q for q in Y_PARAMS if q in self._y_order]
        self._y_order = order
        self._apply_axes()

    def _apply_axes(self, *_):
        if self.prj is None:
            return
        self.plots.configure(x_param=self.x_combo.currentData() or "toa", y_params=list(self._y_order),
                             local_dtoa=self.local_dtoa.isChecked())
        self.plots.set_selection(self.selection)

    def _on_size(self, v):
        self.plots.size_scale = v / 10.0
        self.plots.redraw()
        self.polar.size_scale = v / 10.0
        if self._polar_visible():
            self.polar.redraw()

    def _on_xrange(self, rng):
        self.polar.set_time_window(rng if self.plots.x_param == "toa" else None)

    # ======================================================= ventanas flotantes
    def _shortcut_actions(self):
        return [a for a in self.findChildren(QtGui.QAction) if not a.shortcut().isEmpty()]

    def _make_float(self, title: str, key: str) -> FloatWindow:
        w = FloatWindow(f"{APP_TITLE} · {title}", key, self)
        w.addActions(self._shortcut_actions())
        return w

    def toggle_float_plots(self, on: bool):
        if on and self._plots_win is None:
            self.takeCentralWidget()                       # sin borrar PlotArea
            ph = QtWidgets.QWidget()
            lay = QtWidgets.QVBoxLayout(ph)
            lab = QtWidgets.QLabel("Las gráficas están en una ventana flotante.\n"
                                   "Se puede llevar a otra pantalla y maximizar.")
            lab.setAlignment(Qt.AlignCenter)
            btn = QtWidgets.QPushButton("Volver a acoplar las gráficas")
            btn.clicked.connect(lambda: self.a_float.setChecked(False))
            lay.addStretch(1)
            lay.addWidget(lab)
            lay.addWidget(btn, 0, Qt.AlignCenter)
            lay.addStretch(1)
            self.setCentralWidget(ph)
            w = self._make_float("Gráficas", "plots")
            w.setCentralWidget(self.plots)
            self.plots.hovered.connect(w.statusBar().showMessage)
            w.closed.connect(lambda: self.a_float.setChecked(False))
            self._plots_win = w
            self.plots.show()
            w.show_restored()
        elif not on and self._plots_win is not None:
            w, self._plots_win = self._plots_win, None
            try:
                self.plots.hovered.disconnect(w.statusBar().showMessage)
            except (RuntimeError, TypeError):
                pass
            if w.isVisible():
                self.settings.setValue(f"geom_{w.key}", w.saveGeometry())
                w.hide()
            w.takeCentralWidget()
            self.takeCentralWidget().deleteLater()         # el aviso
            self.setCentralWidget(self.plots)
            self.plots.show()
            w.deleteLater()
        if self.a_float.isChecked() != (self._plots_win is not None):
            self.a_float.blockSignals(True)
            self.a_float.setChecked(self._plots_win is not None)
            self.a_float.blockSignals(False)

    def _polar_visible(self) -> bool:
        return self._polar_win is not None and self._polar_win.isVisible()

    def open_polar(self):
        if self.prj is None:
            return
        if not self.prj.pdw.has("aoa"):
            error_box(self, "Polar", "La captura no tiene AOA")
            return
        if self._polar_win is None:
            self._polar_win = self._make_float("Polar AOA – amplitud", "polar")
            self._polar_win.setCentralWidget(self.polar)
            self.polar.hovered.connect(self._polar_win.statusBar().showMessage)
            self._polar_win.resize(900, 900)
        self.polar.set_time_window(self.plots.x_range() if self.plots.x_param == "toa" else None)
        self.polar.redraw(autorange=True)
        self._polar_win.show_restored()

    # ================================================================ selección
    def on_region(self, idx: np.ndarray, mods):
        if mods & Qt.ShiftModifier:
            new = np.union1d(self.selection, idx)
        elif mods & Qt.ControlModifier:
            new = np.setdiff1d(self.selection, idx, assume_unique=True)
        else:
            new = idx
        self.set_selection(new)

    def set_selection(self, idx: np.ndarray):
        self.selection = np.unique(np.asarray(idx, dtype=np.int64))
        self.plots.set_selection(self.selection)
        self.polar.set_selection(self.selection)
        self._fill_sel_stats()
        self._update_status()
        if self._raster_dlg is not None and self._raster_dlg.isVisible():
            self._raster_dlg._redraw()
        for d in self._tools.values():
            if d.isVisible():
                d.selection_changed(self.selection)

    def _fill_sel_stats(self):
        self.sel_table.setRowCount(0)
        if self.prj is None or self.selection.size == 0:
            return
        st = self.prj.pdw.stats(self.selection, local_dtoa=True)
        self.sel_table.setRowCount(len(st))
        for r, (k, s) in enumerate(st.items()):
            vals = [LABELS.get(k, k) + (" (en selección)" if k == "dtoa" else ""), f"{int(s['n'])}",
                    f"{s['media']:.5g}", f"{s['desv']:.4g}", f"{s['mediana']:.5g}", f"{s['min']:.5g}", f"{s['max']:.5g}"]
            for c, v in enumerate(vals):
                self.sel_table.setItem(r, c, QtWidgets.QTableWidgetItem(v))

    def _require_sel(self) -> bool:
        if self.selection.size == 0:
            self.statusBar().showMessage("No hay PDWs seleccionados", 4000)
            return False
        return True

    def _require_current(self):
        cur = self.prj.ws.current if self.prj else None
        if cur is None:
            error_box(self, "Capas", "No hay capa actual. Marque una en la columna «Act.» o cree una nueva.")
        return cur

    def sel_add(self):
        cur = self._require_current()
        if cur is None or not self._require_sel():
            return
        self._try(lambda: self.log(f"+{self.prj.ws.add_to(cur.id, self.selection)} PDWs a «{cur.name}»"))

    def sel_remove(self):
        cur = self._require_current()
        if cur is None or not self._require_sel():
            return
        self._try(lambda: self.log(f"-{self.prj.ws.remove_from(cur.id, self.selection)} PDWs de «{cur.name}»"))

    def sel_move(self):
        cur = self._require_current()
        if cur is None or not self._require_sel():
            return
        self._try(lambda: self.log(f"{self.prj.ws.move(self.selection, cur.id)} PDWs movidos a «{cur.name}»"))

    def sel_invert(self):
        if self.prj is None:
            return
        parts = [self.prj.ws.indices(l.id) for l in self.prj.ws.selectable_layers()]
        if not parts:
            return
        visible = np.unique(np.concatenate(parts))
        self.set_selection(np.setdiff1d(visible, self.selection, assume_unique=True))

    # ==================================================================== capas
    def on_ws_changed(self):
        self.layers.refresh()
        self.explorer.refresh()
        self._update_status()
        # Varios cambios seguidos (p. ej. crear 10 capas) se redibujan una sola vez: con capturas de
        # decenas de millones de pulsos cada redibujado cuesta segundos.
        if not hasattr(self, "_redraw_timer"):
            self._redraw_timer = QtCore.QTimer(self)
            self._redraw_timer.setSingleShot(True)
            self._redraw_timer.timeout.connect(self._redraw_now)
        self._redraw_timer.start(0)

    def _redraw_now(self):
        self.plots.redraw()
        if self._polar_visible():
            self.polar.redraw()

    def _try(self, fn):
        try:
            return fn()
        except (LayerError, ValueError, KeyError) as e:
            error_box(self, "PULPRO", e)
        return None

    def on_layer_action(self, key: str):
        if self.prj is None:
            return
        ws = self.prj.ws
        sel_ids = self.layers.selected_ids()
        one = sel_ids[0] if sel_ids else (ws.current_id or None)
        if key == "nueva":
            name, ok = QtWidgets.QInputDialog.getText(self, "Nueva capa", "Nombre:", text=f"Capa_{len(ws.user_layers()) + 1:02d}")
            if ok:
                self._try(lambda: ws.new_static(name.strip() or None, []))
        elif key == "desde_sel":
            if not self._require_sel():
                return
            name, ok = QtWidgets.QInputDialog.getText(self, "Nueva capa desde selección", "Nombre:",
                                                      text=f"Capa_{len(ws.user_layers()) + 1:02d}")
            if ok:
                lay = self._try(lambda: ws.new_static(name.strip() or None, self.selection, op="crear desde selección"))
                if lay:
                    self.log(f"Capa «{lay.name}» creada con {lay.indices.size} PDWs")
                    self.set_selection(np.empty(0, dtype=np.int64))
        elif key == "filtro":
            dlg = FilterDialog(self, self, base=one if one and one != ws.RAW_ID else None)
            if dlg.exec():
                lay = self._try(lambda: ws.new_from_filter(dlg.name.text().strip() or "Filtro", dlg.expr.text(),
                                                           dlg.base.currentData(), derived=dlg.derived.isChecked()))
                if lay:
                    self.log(f"Capa «{lay.name}» = {ws.describe_rule(lay)} → {ws.indices(lay.id).size} PDWs")
        elif key == "editar_regla":
            lay = ws.get(one) if one else None
            if lay is None or lay.kind != "derived" or (lay.rule or {}).get("op") != "filter":
                error_box(self, "Capas", "Solo se puede editar la regla de una capa derivada por filtro")
                return
            dlg = FilterDialog(self, self, expr=lay.rule["expr"], name=lay.name, base=lay.rule.get("base"),
                               edit_only=True)
            if dlg.exec():
                self._try(lambda: ws.set_rule(lay.id, {"op": "filter", "expr": dlg.expr.text(),
                                                        "base": dlg.base.currentData()}))
        elif key in ("union", "interseccion", "diferencia"):
            if len(sel_ids) < 2:
                error_box(self, "Capas", "Seleccione al menos dos capas en la tabla (Ctrl+clic)")
                return
            op = {"union": "union", "interseccion": "intersection", "diferencia": "difference"}[key]
            r = QtWidgets.QMessageBox.question(
                self, "Combinar capas",
                "¿Crear una capa DERIVADA (guarda la fórmula y se actualiza si cambian las capas de origen)?\n\n"
                "Sí = derivada · No = estática (copia de los PDWs actuales)",
                QtWidgets.QMessageBox.Yes | QtWidgets.QMessageBox.No | QtWidgets.QMessageBox.Cancel)
            if r == QtWidgets.QMessageBox.Cancel:
                return
            lay = self._try(lambda: ws.combine(op, sel_ids, derived=(r == QtWidgets.QMessageBox.Yes)))
            if lay:
                self.log(f"Capa «{lay.name}» → {ws.indices(lay.id).size} PDWs")
        elif key == "fusionar":
            if len(sel_ids) < 2:
                error_box(self, "Capas", "Seleccione al menos dos capas")
                return
            name, ok = QtWidgets.QInputDialog.getText(self, "Fusionar", "Nombre de la capa resultante:", text="Fusión")
            if not ok:
                return
            r = QtWidgets.QMessageBox.question(self, "Fusionar", "¿Borrar las capas de origen?")
            self._try(lambda: ws.merge(sel_ids, name, delete_sources=r == QtWidgets.QMessageBox.Yes))
        elif key == "dividir":
            if not one:
                return
            dlg = SplitDialog(self, ws.get(one).name, self)
            if dlg.exec():
                param, edges, k = dlg.values()
                out = self._try(lambda: ws.split(one, param, edges=edges, nclusters=k,
                                                 local_dtoa=self.local_dtoa.isChecked()))
                if out:
                    self.log(f"«{ws.get(one).name}» dividida en {len(out)} capas por {SHORT.get(param, param)}")
        elif key == "duplicar" and one:
            self._try(lambda: ws.duplicate(one))
        elif key == "materializar" and one:
            self._try(lambda: ws.materialize(one))
        elif key == "borrar":
            ids = [i for i in sel_ids if not ws.get(i).is_system]
            if not ids:
                return
            names = ", ".join(ws.get(i).name for i in ids)
            if QtWidgets.QMessageBox.question(self, "Borrar capas", f"¿Borrar {names}?\n(Los PDWs de la captura "
                                              "no se borran nunca; se puede deshacer con Ctrl+Z)") \
                    == QtWidgets.QMessageBox.Yes:
                for i in ids:
                    self._try(lambda i=i: ws.delete(i))
        elif key == "promover":
            ids = sel_ids or ([ws.current_id] if ws.current_id else [])
            if not ids:
                error_box(self, "Signal Explorer", "Seleccione las capas a promover")
                return
            name, ok = QtWidgets.QInputDialog.getText(self, "Promover a haz", "Nombre del haz:",
                                                      text=f"Beam_{len(self.prj.explorer.of_kind('beam')) + 1:02d}")
            if ok:
                b = self._try(lambda: self.prj.explorer.promote(ids, name.strip() or None))
                if b:
                    self.log(f"Haz «{b.name}» creado con {self.prj.explorer.indices(b.id).size} PDWs")
        elif key == "seleccionar_capa" and one:
            self.set_selection(ws.indices(one))
        elif key == "seleccionar_capa_actual":
            if ws.current_id:
                self.set_selection(ws.indices(ws.current_id))
        elif key == "solo_esta" and one:
            self._show_only([one])
        elif key == "mostrar_todas":
            ws.checkpoint()
            for l in ws.layers.values():
                if l.kind != "residual":
                    l.visible = True
            ws._changed()
        elif key == "descripcion" and one:
            lay = ws.get(one)
            txt, ok = QtWidgets.QInputDialog.getMultiLineText(self, "Descripción", lay.name, lay.description)
            if ok:
                self._try(lambda: ws.set_props(one, description=txt))
        elif key == "historial" and one:
            lay = ws.get(one)
            lines = [f"Capa «{lay.name}» ({lay.kind}) — {ws.indices(one).size} PDWs",
                     f"Definición: {ws.describe_rule(lay)}", f"Creada por {lay.created_by} el {lay.created_at}", ""]
            lines += [f"{h['fecha']}  {h['usuario']:12s} {h['op']:18s} {h['detalle']}" for h in lay.history]
            TextDialog(f"Historial de {lay.name}", "\n".join(lines), self).exec()
        elif key == "exportar_layer" and one:
            path, _ = QtWidgets.QFileDialog.getSaveFileName(self, "Exportar capa",
                                                            os.path.join(self._dir(), ws.get(one).name + LAYER_EXT),
                                                            f"Capa PULPRO (*{LAYER_EXT})")
            if path:
                self._try(lambda: self.prj.export_layer(one, path))
                self.log(f"Capa exportada a {path}")
        elif key == "exportar_mcm" and one:
            self._write_mcm(ws.indices(one), ws.get(one).name)
        elif key == "importar_layer":
            path, _ = QtWidgets.QFileDialog.getOpenFileName(self, "Importar capa", self._dir(),
                                                            f"Capa PULPRO (*{LAYER_EXT})")
            if path:
                lay = self._try(lambda: self.prj.import_layer(path))
                if lay:
                    self.log(f"Capa «{lay.name}» importada: {ws.indices(lay.id).size} PDWs")

    def _show_only(self, layer_ids: list[str]):
        ws = self.prj.ws
        ws.checkpoint()
        for l in ws.layers.values():
            l.visible = l.id in layer_ids
        ws._changed()

    def undo(self):
        if self.prj:
            self.prj.ws.undo()

    def redo(self):
        if self.prj:
            self.prj.ws.redo()

    # ========================================================= Signal Explorer
    def on_explorer_action(self, key: str):
        if self.prj is None:
            return
        ex = self.prj.explorer
        sel = self.explorer.selected_ids()
        try:
            if key == "haz":
                self.on_layer_action("promover")
            elif key in ("modo", "emisor", "hipotesis"):
                need = {"modo": "beam", "emisor": "mode", "hipotesis": "beam"}[key]
                kind = {"modo": "mode", "emisor": "emitter", "hipotesis": "hypothesis"}[key]
                members = self.explorer.selected_ids(need)
                if not members:
                    error_box(self, "Signal Explorer", f"Seleccione primero los {'haces' if need == 'beam' else 'modos'}")
                    return
                name, ok = QtWidgets.QInputDialog.getText(self, "Signal Explorer", "Nombre:",
                                                          text=f"{kind.capitalize()}_{len(ex.of_kind(kind)) + 1:02d}")
                if not ok:
                    return
                cat = ""
                if kind == "mode":
                    cat, ok = QtWidgets.QInputDialog.getItem(self, "Tipo de modo", "Categoría:", MODE_TYPES, 0, True)
                    if not ok:
                        cat = ""
                ent = ex.create(kind, name.strip() or kind, members, category=cat)
                self.log(f"{kind} «{ent.name}» creado con {ex.indices(ent.id).size} PDWs")
            elif not sel:
                error_box(self, "Signal Explorer", "Seleccione una entidad en el árbol")
            elif key == "ver" or key == "mostrar_solo":
                self._show_only(sum((ex.layer_ids(e) for e in sel), []))
            elif key == "seleccionar":
                self.set_selection(np.unique(np.concatenate([ex.indices(e) for e in sel])))
            elif key == "genealogia":
                text = "\n\n".join("\n".join(ex.genealogy(e)) for e in sel)
                TextDialog("Genealogía / trazabilidad", text, self).exec()
            elif key == "propiedades":
                e = ex.get(sel[0])
                name, ok = QtWidgets.QInputDialog.getText(self, "Propiedades", "Nombre:", text=e.name)
                if not ok:
                    return
                notes, ok2 = QtWidgets.QInputDialog.getMultiLineText(self, "Propiedades", "Notas:", e.notes)
                ex.update(e.id, name=name.strip() or e.name, notes=notes if ok2 else e.notes)
            elif key == "borrar":
                for e in sel:
                    ex.delete(e)
            elif key == "pri":
                idx = np.unique(np.concatenate([ex.indices(e) for e in sel]))
                self.open_pri(extra=[(f"Entidad: {ex.get(sel[0]).name}", lambda idx=idx: idx)])
        except (ValueError, KeyError, LayerError) as e:
            error_box(self, "Signal Explorer", e)

    # ============================================================ herramientas
    def _pri_sources(self, extra=None):
        ws = self.prj.ws
        out = [("Selección actual", lambda: self.selection)]

        def union(ids):
            parts = [ws.indices(i) for i in ids if i in ws.layers]
            return np.unique(np.concatenate(parts)) if parts else np.empty(0, dtype=np.int64)

        # Varias capas a la vez (Mejora de PULPRO): las marcadas en el panel de capas o todas las visibles.
        out.append(("Capas marcadas en el panel (unión)", lambda: union(self.layers.selected_ids())))
        out.append(("Capas visibles (unión)", lambda: union([l.id for l in ws.ordered()
                                                              if l.visible and not l.is_system])))
        if ws.current is not None:
            cid = ws.current_id
            out.append((f"Capa actual: {ws.current.name}", lambda cid=cid: ws.indices(cid)))
        for l in ws.ordered():
            if l.id != ws.current_id and not l.frozen:
                out.append((f"Capa: {l.name}", lambda lid=l.id: ws.indices(lid)))
        return (extra or []) + out

    def open_pri(self, extra=None):
        if self.prj is None:
            return
        if self._pri_dlg is None:
            self._pri_dlg = PriDialog(self, self)
            self._pri_dlg.createLayers.connect(self._layers_from_pri)
            self._pri_dlg.selectPulses.connect(self.set_selection)
            self._pri_dlg.openRaster.connect(self.open_raster)
        srcs = self._pri_sources(extra)
        cur = next((i for i, (lab, _) in enumerate(srcs) if lab.startswith("Capa actual")), 0)
        default = 0 if extra else (0 if self.selection.size else (cur if self.prj.ws.current else 0))
        if not extra and self.selection.size == 0 and self.prj.ws.current is None:
            default = next((i for i, (lab, _) in enumerate(srcs) if "RAW" in lab), 0)
        self._pri_dlg.set_sources(srcs, default)
        self._pri_dlg.show()
        self._pri_dlg.raise_()

    def _layers_from_pri(self, items):
        ws = self.prj.ws
        assign_only_free = QtWidgets.QMessageBox.question(
            self, "Crear capas", f"Se van a crear {len(items)} capas.\n\n¿Mover los pulsos (quitarlos de otras "
            "capas estáticas)?\nNo = solo copiarlos a las nuevas capas.") == QtWidgets.QMessageBox.Yes
        for it in items:
            lay = ws.new_static(it["nombre"], it["idx"], description=it["nota"], op="crear desde PRI",
                                detail=it["nota"], make_current=False)
            if assign_only_free:
                ws.move(it["idx"], lay.id)
            self.log(f"Capa «{lay.name}» creada desde cálculo de PRI ({it['idx'].size} PDWs)")

    def open_hist(self):
        if self.prj is None:
            return
        if self._hist_dlg is None:
            self._hist_dlg = HistogramDialog(self, self)
        self._hist_dlg.show()
        self._hist_dlg.raise_()
        self._hist_dlg.refresh()

    def open_raster(self, pri_value=None, src_idx=None):
        if self.prj is None:
            return
        if self._raster_dlg is None:
            self._raster_dlg = RasterDialog(self, self)
            self._raster_dlg.selectPulses.connect(self.on_region)
        if src_idx is None:
            ws = self.prj.ws
            if self.selection.size:
                src_idx = self.selection
            elif ws.current is not None:
                src_idx = ws.indices(ws.current_id)
            else:
                src_idx = ws.indices(ws.RAW_ID)
        self._raster_dlg.set_data(pri_value, src_idx)
        self._raster_dlg.show()
        self._raster_dlg.raise_()

    # ======================================================= análisis fase 2
    def open_tool(self, cls):
        if self.prj is None:
            return None
        key = cls.__name__
        dlg = self._tools.get(key)
        if dlg is None:
            dlg = cls(self, self)
            self._tools[key] = dlg
            dlg.refresh_sources()
        else:
            dlg.refresh_sources(keep=True)
        dlg.show()
        dlg.raise_()
        return dlg

    def layer_from_indices(self, name: str, idx, note: str = "", move: bool = False):
        ws = self.prj.ws
        lay = self._try(lambda: ws.new_static(name, idx, description=note, op="crear desde análisis",
                                              detail=note, make_current=False))
        if lay is None:
            return None
        if move:
            self._try(lambda: ws.move(idx, lay.id))
        self.log(f"Capa «{lay.name}» creada con {np.size(idx)} PDWs ({note})")
        return lay

    def signal_file(self, ask: bool = True, force_dialog: bool = False) -> SignalFile | None:
        """Fichero de señal bruta de la captura: el del proyecto, el que indica el .mcm o uno elegido."""
        if self.prj is None:
            return None
        if self._signal is not None and not force_dialog:
            return self._signal
        path = None if force_dialog else (self.prj.signal_path or signal_for_mcm(self.prj.pdw))
        if path is None:
            if not (ask or force_dialog):
                return None
            start = os.path.dirname(self.prj.pdw.source) if self.prj.pdw.source not in ("", "sintético") else self._dir()
            pats = " ".join("*" + e for e in SIGNAL_EXTS)
            path, _ = QtWidgets.QFileDialog.getOpenFileName(
                self, "Fichero de señal bruta (AM/FM/I/Q)", start,
                f"Señal Tektronix, PDA, LeCroy, R&S ({pats});;Osciloscopio R&S (*.bin);;"
                f"Analizador/generador R&S (*.iq.tar *.iqw *.wv);;NG-PDW con señal (*.ngpdw);;Todos (*.*)")
            if not path:
                return None
        try:
            self._signal = SignalFile(path)
        except (SignalError, OSError, ValueError) as e:
            error_box(self, "Fichero de señal", e)
            return None
        if force_dialog or path != signal_for_mcm(self.prj.pdw):
            self.prj.signal_path = self._signal.path
        self.log("Señal bruta: " + self._signal.describe())
        return self._signal

    def open_pri_patterns(self):
        if self.prj is not None:
            PriPatternDialog(self, self).exec()

    def assign_pri_patterns(self, src_idx, candidates, origin: str):
        """Desde la ventana de PRI: patrón PRI precalculado para los pulsos de los trenes."""
        pdw = self.prj.pdw
        feats = {k: (pdw.get(k) if pdw.has(k) else None) for k in ("pf", "aoa")}
        out = self.prj.pri_patterns.assign_candidates(src_idx, pdw.get("toa"), candidates, origin, features=feats)
        self.log("PRI precalculado asignado: " + "; ".join(
            f"{PRI_TYPES[p['code']]} {p['pri_min']:.2f}–{p['pri_max']:.2f} µs ({n} pulsos)" for p, n in out))
        self.statusBar().showMessage(f"PRI precalculado asignado a {sum(n for _, n in out)} pulsos "
                                     "(se grabará en NG-PDW)", 6000)
        return out

    def store_result(self, entry: dict):
        self.prj.analysis_results.append(entry)
        self.log(f"Resultado guardado: {entry.get('tipo')} sobre {entry.get('datos')}")
        self.statusBar().showMessage("Resultado guardado en el proyecto (Análisis → Resultados / informe)", 5000)

    def open_report(self):
        if self.prj is None:
            return
        ReportDialog(self, self).exec()

    # ================================================================== varios
    def log(self, msg: str):
        self.logw.appendPlainText(f"{datetime.now():%H:%M:%S}  {msg}")

    def _update_status(self):
        if self.prj is None:
            return
        ws = self.prj.ws
        cur = ws.current.name if ws.current else "—"
        res = ws.indices(ws.RESIDUAL_ID).size
        self.status_info.setText(
            f"{len(self.prj.pdw)} PDWs · {len(ws.user_layers())} capas · residual {res} "
            f"({100 * res / max(len(self.prj.pdw), 1):.1f} %) · capa actual: {cur} · seleccionados: {self.selection.size}")
        self.a_undo.setEnabled(ws.can_undo())
        self.a_redo.setEnabled(ws.can_redo())

    def about(self):
        box = QtWidgets.QMessageBox(self)
        box.setWindowTitle("Acerca de PULPRO")
        box.setIconPixmap(branding.pixmap("logo_pulpro.png", width=220))
        box.setText(f"<b>PULPRO</b> — Pulse Processor<br><b>{VERSION_TEXT}</b><br><br>"
                    "Editor de ficheros de pulsos y desentrelazado por capas, heredero del módulo "
                    "«Análisis Radar» de SITRADISER v6.1.<br><br>"
                    "Layer Workspace + Signal Explorer según la arquitectura ELINT del proyecto.<br><br>"
                    "DAS Photonics · em&amp;e group")
        box.exec()

    def _recent(self) -> list[str]:
        v = self.settings.value("recientes", [])
        return [v] if isinstance(v, str) else list(v or [])

    def _add_recent(self, path: str):
        r = [path] + [x for x in self._recent() if x != path]
        self.settings.setValue("recientes", r[:8])

    def shortcuts_help(self):
        TextDialog("Atajos de teclado", "\n".join([
            "1 / 2 / 3     Navegar / rectángulo / lazo",
            "Arrastrar      seleccionar (Mayús = añadir, Ctrl = quitar de la selección)",
            "Rueda          zoom;  botón derecho: menú de la gráfica",
            "N              nueva capa desde la selección",
            "A / R / M      añadir / quitar / mover la selección a la capa actual",
            "S              seleccionar la capa actual",
            "I              invertir la selección",
            "Esc            desmarcar todo",
            "Inicio         ver todo",
            "Ctrl+Z / Ctrl+Y deshacer / rehacer",
            "Ctrl+P         cálculo de PRI",
            "Ctrl+H         histogramas",
            "Ctrl+R         raster TOA módulo PRI",
            "Ctrl+F         capa por filtro",
            "Ctrl+Shift+F   gráficas en ventana flotante (otra pantalla) / acoplar",
            "Ctrl+Shift+P   polar AOA – amplitud",
            "Ctrl+Shift+I   análisis automático e interpulso",
            "Ctrl+Shift+S   análisis de scan",
            "Ctrl+Shift+G   análisis grupal",
            "Ctrl+Shift+R   resultados / informe",
            "Ctrl+Shift+T   análisis intrapulso",
        ]), self).exec()

    def closeEvent(self, ev):
        if not self._confirm_discard():
            ev.ignore()
            return
        self.settings.setValue("geometry", self.saveGeometry())
        floating = self._plots_win is not None
        if self._polar_win is not None:
            if self._polar_win.isVisible():
                self.settings.setValue("geom_polar", self._polar_win.saveGeometry())
            self._polar_win.hide()
        if floating:
            self.a_float.setChecked(False)
        self.settings.setValue("plots_floating", floating)
        super().closeEvent(ev)


def ask_iqw_params(parent, path: str):
    """Muestreo, RF y orden de las muestras de un .iqw de Rohde & Schwarz (no llevan cabecera)."""
    dlg = QtWidgets.QDialog(parent)
    dlg.setWindowTitle("Fichero .iqw de Rohde & Schwarz")
    f = QtWidgets.QFormLayout(dlg)
    f.addRow(QtWidgets.QLabel(f"{os.path.basename(path)} no lleva cabecera: indique cómo se grabó."))
    fs = QtWidgets.QDoubleSpinBox(decimals=6, maximum=1e5, value=10.0, suffix=" MHz")
    rf = QtWidgets.QDoubleSpinBox(decimals=6, maximum=1e6, value=0.0, suffix=" MHz")
    order = QtWidgets.QComboBox()
    order.addItems(["I,Q,I,Q… (intercalado)", "I,I,I…Q,Q,Q… (por bloques)"])
    f.addRow("Muestreo", fs)
    f.addRow("RF de sintonía", rf)
    f.addRow("Orden de las muestras", order)
    bb = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Ok | QtWidgets.QDialogButtonBox.Cancel)
    bb.accepted.connect(dlg.accept)
    bb.rejected.connect(dlg.reject)
    f.addRow(bb)
    if dlg.exec() != QtWidgets.QDialog.Accepted:
        return None
    return fs.value() * 1e6, rf.value() * 1e6, "bloques" if order.currentIndex() else "IQIQ"


def _excepthook(etype, value, tb):
    txt = "".join(traceback.format_exception(etype, value, tb))
    sys.stderr.write(txt)
    app = QtWidgets.QApplication.instance()
    if app is not None:
        QtWidgets.QMessageBox.critical(None, "PULPRO - error inesperado", txt[-3000:])


def apply_theme(app: QtWidgets.QApplication) -> None:
    """Tema oscuro (Fusion) coherente con el fondo de las gráficas."""
    app.setStyle("Fusion")
    pal = QtGui.QPalette()
    for role, col in ((QtGui.QPalette.Window, "#2b2d31"), (QtGui.QPalette.WindowText, "#e4e6ea"),
                      (QtGui.QPalette.Base, "#1e1f22"), (QtGui.QPalette.AlternateBase, "#2b2d31"),
                      (QtGui.QPalette.Text, "#e4e6ea"), (QtGui.QPalette.Button, "#3a3d42"),
                      (QtGui.QPalette.ButtonText, "#e4e6ea"), (QtGui.QPalette.Highlight, "#3d6fd6"),
                      (QtGui.QPalette.HighlightedText, "#ffffff"), (QtGui.QPalette.ToolTipBase, "#2b2d31"),
                      (QtGui.QPalette.ToolTipText, "#e4e6ea")):
        pal.setColor(role, QtGui.QColor(col))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.Text, QtGui.QColor("#777"))
    pal.setColor(QtGui.QPalette.Disabled, QtGui.QPalette.ButtonText, QtGui.QColor("#777"))
    app.setPalette(pal)


def main(argv=None):
    argv = list(sys.argv if argv is None else argv)
    app = QtWidgets.QApplication.instance() or QtWidgets.QApplication(argv)
    app.setApplicationName("PULPRO")
    app.setWindowIcon(branding.app_icon())
    apply_theme(app)
    sys.excepthook = _excepthook
    sp = branding.splash()
    sp.show()
    app.processEvents()
    w = MainWindow()
    w.show()
    QtCore.QTimer.singleShot(1200, lambda: sp.finish(w))
    args = [a for a in argv[1:] if not a.startswith("-")]
    if args:
        path = args[0]
        if path.lower().endswith(PROJECT_EXT):
            w.open_project(path)
        else:
            w.open_mcm(path)
    elif "--demo" in argv:
        w.open_demo()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
