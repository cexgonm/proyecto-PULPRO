"""Administrador de capas (equivalente al administrador de propiedades de capas de AutoCAD)."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from pulpro.core.layers import SYMBOLS, LayerError
from pulpro.gui.widgets import color_icon, error_box

Qt = QtCore.Qt

COL_CUR, COL_VIS, COL_FRZ, COL_LCK, COL_COLOR, COL_NAME, COL_TYPE, COL_N = range(8)
HEADERS = ["Act.", "Visible", "Congelada", "Bloq.", "Color", "Nombre", "Tipo", "PDWs"]
HEADER_TIPS = [
    "Capa actual: los PDWs que se añaden van a esta capa",
    "Bombilla: mostrar u ocultar la capa (sigue contando para el análisis)",
    "Sol/copo: la capa no se dibuja, no se puede seleccionar y no entra en el análisis",
    "Candado: se ve y se selecciona, pero no se puede modificar",
    "Color de representación (doble clic para cambiar)",
    "Nombre (doble clic para renombrar)",
    "raw = captura, residual = no asignados, static = PDWs fijos, derived = regla",
    "Número de PDWs",
]
KIND_TXT = {"raw": "RAW", "residual": "Residual", "static": "Estática", "derived": "Derivada"}


class LayerPanel(QtWidgets.QWidget):
    """Tabla de capas + botones de operaciones. La lógica la ejecuta la ventana principal."""

    action = QtCore.Signal(str)          # nombre de la acción pedida por el usuario
    layerActivated = QtCore.Signal(str)  # doble clic sobre una capa

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ws = None
        self._updating = False
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        self.table = QtWidgets.QTableWidget(0, len(HEADERS))
        self.table.setHorizontalHeaderLabels(HEADERS)
        for i, tip in enumerate(HEADER_TIPS):
            self.table.horizontalHeaderItem(i).setToolTip(tip)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        hh = self.table.horizontalHeader()
        for c in (COL_CUR, COL_VIS, COL_FRZ, COL_LCK, COL_COLOR):
            hh.setSectionResizeMode(c, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_NAME, QtWidgets.QHeaderView.Stretch)
        hh.setSectionResizeMode(COL_TYPE, QtWidgets.QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(COL_N, QtWidgets.QHeaderView.ResizeToContents)
        self.table.cellClicked.connect(self._on_click)
        self.table.cellDoubleClicked.connect(self._on_double)
        self.table.setContextMenuPolicy(Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._menu)
        v.addWidget(self.table)

        grid = QtWidgets.QGridLayout()
        buttons = [
            ("Nueva", "nueva", "Nueva capa vacía (pasa a ser la actual)"),
            ("Desde selección", "desde_sel", "Nueva capa con los PDWs seleccionados  [N]"),
            ("Filtro…", "filtro", "Nueva capa por filtro paramétrico (derivada o estática)"),
            ("Duplicar", "duplicar", "Copia estática de la capa"),
            ("Unión", "union", "A ∪ B ∪ ... (selecciona 2 o más capas)"),
            ("Intersección", "interseccion", "A ∩ B ∩ ..."),
            ("Diferencia", "diferencia", "A − B − ... (en el orden de la tabla)"),
            ("Fusionar", "fusionar", "Convierte varias capas en una sola"),
            ("Dividir…", "dividir", "Divide la capa por intervalos o agrupamiento de un descriptor"),
            ("Materializar", "materializar", "Convierte una capa derivada (o Residual) en estática"),
            ("Promover a haz", "promover", "Crea un haz en el Signal Explorer con las capas seleccionadas"),
            ("Borrar", "borrar", "Borra las capas seleccionadas"),
        ]
        for i, (txt, key, tip) in enumerate(buttons):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            grid.addWidget(b, i // 3, i % 3)
        v.addLayout(grid)

    # --------------------------------------------------------------- datos
    def set_workspace(self, ws) -> None:
        self.ws = ws
        self.refresh()

    def refresh(self) -> None:
        if self.ws is None:
            self.table.setRowCount(0)
            return
        keep = set(self.selected_ids())
        self._updating = True
        layers = self.ws.ordered()
        self.table.setRowCount(len(layers))
        for r, lay in enumerate(layers):
            n = self.ws.indices(lay.id).size
            cur = QtWidgets.QTableWidgetItem("●" if lay.id == self.ws.current_id else "")
            cur.setTextAlignment(Qt.AlignCenter)
            self.table.setItem(r, COL_CUR, cur)
            for col, val in ((COL_VIS, lay.visible), (COL_FRZ, lay.frozen), (COL_LCK, lay.locked)):
                it = QtWidgets.QTableWidgetItem()
                it.setFlags(Qt.ItemIsEnabled | Qt.ItemIsSelectable)
                it.setCheckState(Qt.Checked if val else Qt.Unchecked)
                self.table.setItem(r, col, it)
            ci = QtWidgets.QTableWidgetItem()
            ci.setIcon(color_icon(lay.color))
            self.table.setItem(r, COL_COLOR, ci)
            name = QtWidgets.QTableWidgetItem(lay.name)
            name.setData(Qt.UserRole, lay.id)
            tip = self.ws.describe_rule(lay)
            if lay.description:
                tip += "\n" + lay.description
            name.setToolTip(tip)
            if lay.is_system:
                f = name.font()
                f.setItalic(True)
                name.setFont(f)
            if lay.frozen:
                name.setForeground(QtGui.QColor("#7a7a7a"))
            self.table.setItem(r, COL_NAME, name)
            self.table.setItem(r, COL_TYPE, QtWidgets.QTableWidgetItem(KIND_TXT.get(lay.kind, lay.kind)))
            ni = QtWidgets.QTableWidgetItem(str(n))
            ni.setTextAlignment(Qt.AlignRight | Qt.AlignVCenter)
            self.table.setItem(r, COL_N, ni)
        sm = self.table.selectionModel()
        sm.clearSelection()
        for r, lay in enumerate(layers):
            if lay.id in keep:
                sm.select(self.table.model().index(r, 0),
                          QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
        self._updating = False

    def layer_id_at(self, row: int) -> str | None:
        it = self.table.item(row, COL_NAME)
        return it.data(Qt.UserRole) if it else None

    def selected_ids(self) -> list[str]:
        rows = sorted({i.row() for i in self.table.selectedIndexes()})
        return [lid for lid in (self.layer_id_at(r) for r in rows) if lid]

    # --------------------------------------------------------- interacción
    def _on_click(self, row: int, col: int) -> None:
        if self._updating or self.ws is None:
            return
        lid = self.layer_id_at(row)
        if lid is None:
            return
        lay = self.ws.get(lid)
        try:
            if col == COL_CUR:
                self.ws.set_current(None if self.ws.current_id == lid else lid)
            elif col == COL_VIS:
                self.ws.set_props(lid, visible=not lay.visible)
            elif col == COL_FRZ:
                self.ws.set_props(lid, frozen=not lay.frozen)
            elif col == COL_LCK:
                self.ws.set_props(lid, locked=not lay.locked)
        except LayerError as e:
            error_box(self, "Capas", e)
            self.refresh()

    def _on_double(self, row: int, col: int) -> None:
        lid = self.layer_id_at(row)
        if lid is None:
            return
        lay = self.ws.get(lid)
        try:
            if col == COL_COLOR:
                c = QtWidgets.QColorDialog.getColor(QtGui.QColor(lay.color), self, f"Color de {lay.name}")
                if c.isValid():
                    self.ws.set_props(lid, color=c.name())
            elif col == COL_NAME and not lay.is_system:
                txt, ok = QtWidgets.QInputDialog.getText(self, "Renombrar capa", "Nombre:", text=lay.name)
                if ok and txt.strip():
                    self.ws.set_props(lid, name=txt.strip())
            else:
                self.layerActivated.emit(lid)
        except LayerError as e:
            error_box(self, "Capas", e)

    def _menu(self, pos) -> None:
        row = self.table.rowAt(pos.y())
        lid = self.layer_id_at(row) if row >= 0 else None
        m = QtWidgets.QMenu(self)
        if lid:
            lay = self.ws.get(lid)
            m.addAction("Hacer actual", lambda: self._safe(lambda: self.ws.set_current(lid)))
            m.addAction("Seleccionar sus PDWs", lambda: self.action.emit("seleccionar_capa"))
            m.addAction("Mostrar solo esta capa", lambda: self.action.emit("solo_esta"))
            m.addSeparator()
            sub = m.addMenu("Símbolo")
            for s in SYMBOLS:
                sub.addAction(s, lambda s=s: self._safe(lambda: self.ws.set_props(lid, symbol=s)))
            sub2 = m.addMenu("Tamaño")
            for s in (2, 3, 4, 5, 6, 8, 10, 12):
                sub2.addAction(str(s), lambda s=s: self._safe(lambda: self.ws.set_props(lid, size=s)))
            sub3 = m.addMenu("Transparencia")
            for a in (1.0, 0.8, 0.6, 0.4, 0.2):
                sub3.addAction(f"{int(a * 100)} %", lambda a=a: self._safe(lambda: self.ws.set_props(lid, alpha=a)))
            m.addAction("Subir prioridad visual", lambda: self._safe(lambda: self.ws.set_props(lid, priority=lay.priority + 2)))
            m.addAction("Bajar prioridad visual", lambda: self._safe(lambda: self.ws.set_props(lid, priority=lay.priority - 2)))
            m.addAction("Descripción…", lambda: self.action.emit("descripcion"))
            if lay.kind == "derived":
                m.addAction("Editar regla…", lambda: self.action.emit("editar_regla"))
            m.addSeparator()
            m.addAction("Historial / trazabilidad…", lambda: self.action.emit("historial"))
            m.addAction("Exportar capa (.layer)…", lambda: self.action.emit("exportar_layer"))
            m.addAction("Grabar PDWs de la capa (.mcm / NG-PDW)…", lambda: self.action.emit("exportar_mcm"))
        m.addAction("Importar capa (.layer)…", lambda: self.action.emit("importar_layer"))
        m.addAction("Mostrar todas", lambda: self.action.emit("mostrar_todas"))
        m.exec(self.table.viewport().mapToGlobal(pos))

    def _safe(self, fn) -> None:
        try:
            fn()
        except LayerError as e:
            error_box(self, "Capas", e)
