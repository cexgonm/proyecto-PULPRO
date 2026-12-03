"""Signal Explorer: árbol de haces, modos, emisores e hipótesis."""
from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from pulpro.core.explorer import KINDS
from pulpro.gui.widgets import color_icon

Qt = QtCore.Qt

GROUPS = [("beam", "Haces"), ("mode", "Modos"), ("emitter", "Emisores"), ("hypothesis", "Hipótesis")]


class ExplorerPanel(QtWidgets.QWidget):
    action = QtCore.Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.ex = None
        v = QtWidgets.QVBoxLayout(self)
        v.setContentsMargins(2, 2, 2, 2)
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setHeaderLabels(["Entidad", "PDWs", "Info"])
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.ExtendedSelection)
        self.tree.itemDoubleClicked.connect(lambda *_: self.action.emit("ver"))
        self.tree.setContextMenuPolicy(Qt.CustomContextMenu)
        self.tree.customContextMenuRequested.connect(self._menu)
        v.addWidget(self.tree)
        grid = QtWidgets.QGridLayout()
        buttons = [
            ("Haz ← capas", "haz", "Promueve las capas seleccionadas en el administrador a un haz"),
            ("Modo ← haces", "modo", "Agrupa los haces seleccionados en un modo"),
            ("Emisor ← modos", "emisor", "Agrupa los modos seleccionados en un emisor"),
            ("Hipótesis ← haces", "hipotesis", "Interpretación alternativa con los haces seleccionados"),
            ("Mostrar solo", "mostrar_solo", "Deja visibles solo las capas de la entidad"),
            ("Seleccionar PDWs", "seleccionar", "Selecciona los PDWs de la entidad"),
            ("Genealogía…", "genealogia", "Trazabilidad completa hasta los PDWs"),
            ("Propiedades…", "propiedades", "Nombre, categoría y notas"),
            ("Borrar", "borrar", "Borra la entidad (no borra las capas)"),
        ]
        for i, (txt, key, tip) in enumerate(buttons):
            b = QtWidgets.QPushButton(txt)
            b.setToolTip(tip)
            b.clicked.connect(lambda _=False, k=key: self.action.emit(k))
            grid.addWidget(b, i // 3, i % 3)
        v.addLayout(grid)

    def set_explorer(self, ex) -> None:
        self.ex = ex
        self.refresh()

    def refresh(self) -> None:
        self.tree.clear()
        if self.ex is None:
            return
        for kind, title in GROUPS:
            ents = self.ex.of_kind(kind)
            top = QtWidgets.QTreeWidgetItem([f"{title} ({len(ents)})", "", ""])
            top.setFlags(Qt.ItemIsEnabled)
            self.tree.addTopLevelItem(top)
            for e in ents:
                n = self.ex.indices(e.id).size
                info = e.category or ", ".join(f"{k}={v}" for k, v in list(e.params.items())[:2])
                it = QtWidgets.QTreeWidgetItem([e.name, str(n), info])
                it.setData(0, Qt.UserRole, e.id)
                it.setIcon(0, color_icon(e.color))
                it.setToolTip(0, e.notes or KINDS[e.kind])
                for m in e.members:
                    if kind == "beam":
                        lay = self.ex.ws.layers.get(m)
                        label = f"capa «{lay.name}»" if lay else f"capa {m} (borrada)"
                        cnt = self.ex.ws.indices(m).size if lay else ""
                    else:
                        sub = self.ex.entities.get(m)
                        label = f"{KINDS[sub.kind].lower()} «{sub.name}»" if sub else m
                        cnt = self.ex.indices(m).size if sub else ""
                    child = QtWidgets.QTreeWidgetItem([label, str(cnt), ""])
                    child.setFlags(Qt.ItemIsEnabled)
                    it.addChild(child)
                top.addChild(it)
            top.setExpanded(True)
        self.tree.resizeColumnToContents(0)

    def selected_ids(self, kind: str | None = None) -> list[str]:
        out = []
        for it in self.tree.selectedItems():
            eid = it.data(0, Qt.UserRole)
            if eid and (kind is None or self.ex.get(eid).kind == kind):
                out.append(eid)
        return out

    def _menu(self, pos) -> None:
        m = QtWidgets.QMenu(self)
        for txt, key in (("Mostrar solo", "mostrar_solo"), ("Seleccionar PDWs", "seleccionar"),
                         ("Genealogía…", "genealogia"), ("Propiedades…", "propiedades"),
                         ("Calcular PRI del haz…", "pri"), ("Borrar", "borrar")):
            m.addAction(txt, lambda k=key: self.action.emit(k))
        m.exec(self.tree.viewport().mapToGlobal(pos))
