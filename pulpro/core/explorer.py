"""Signal Explorer: conocimiento consolidado (haces, modos, emisores, hipótesis).

* Haz (beam): familia coherente de emisiones. Se obtiene promoviendo una o
  varias capas.
* Modo: agrupa haces relacionados funcionalmente (búsqueda, seguimiento...).
* Emisor: agrupa modos de una misma fuente.
* Hipótesis: una interpretación alternativa formada por un conjunto de haces.

Toda entidad guarda de qué capas procede, quién la creó y cuándo, y una copia
de los índices en el momento de la promoción. Si la capa de origen cambia, el
haz usa la capa viva; si la capa se borra, se conserva la copia.
"""
from __future__ import annotations

import uuid
from dataclasses import asdict, dataclass, field

import numpy as np

from pulpro.core.layers import LayerWorkspace, _now, _user, decode_idx, encode_idx

KINDS = {
    "beam": "Haz",
    "mode": "Modo",
    "emitter": "Emisor",
    "hypothesis": "Hipótesis",
}
CHILD_KIND = {"mode": "beam", "emitter": "mode", "hypothesis": "beam", "beam": "layer"}
MODE_TYPES = ["Búsqueda", "Seguimiento", "Adquisición", "Guiado", "TWS", "Otro"]


@dataclass
class Entity:
    id: str
    kind: str
    name: str
    members: list[str] = field(default_factory=list)   # capas (haz) o entidades hijas
    color: str = "#4363d8"
    notes: str = ""
    category: str = ""                                   # p. ej. tipo de modo
    params: dict = field(default_factory=dict)           # PRI, RF, PW medidos...
    snapshot: dict = field(default_factory=dict)         # capa -> índices codificados
    created_by: str = field(default_factory=_user)
    created_at: str = field(default_factory=_now)
    history: list[dict] = field(default_factory=list)

    def log(self, op: str, detail: str = "") -> None:
        self.history.append({"fecha": _now(), "usuario": _user(), "op": op, "detalle": detail})

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "Entity":
        return cls(**d)


class SignalExplorer:
    def __init__(self, ws: LayerWorkspace):
        self.ws = ws
        self.entities: dict[str, Entity] = {}
        self._listeners = []

    def subscribe(self, fn) -> None:
        self._listeners.append(fn)

    def _changed(self) -> None:
        for fn in list(self._listeners):
            fn()

    def _new_id(self, kind: str) -> str:
        prefix = {"beam": "B", "mode": "M", "emitter": "E", "hypothesis": "H"}[kind]
        return f"{prefix}-{uuid.uuid4().hex[:6]}"

    def of_kind(self, kind: str) -> list[Entity]:
        return [e for e in self.entities.values() if e.kind == kind]

    def get(self, eid: str) -> Entity:
        return self.entities[eid]

    # ------------------------------------------------------------ creación
    def create(self, kind: str, name: str, members: list[str], color: str | None = None,
               category: str = "", notes: str = "") -> Entity:
        if kind not in KINDS:
            raise ValueError(f"Tipo de entidad desconocido: {kind}")
        if not members:
            raise ValueError("Una entidad necesita al menos un miembro")
        child = CHILD_KIND[kind]
        for m in members:
            if child == "layer":
                self.ws.get(m)
            elif m not in self.entities or self.entities[m].kind != child:
                raise ValueError(f"{m} no es un {KINDS[child].lower()}")
        ent = Entity(self._new_id(kind), kind, name, list(members), color=color or "#4363d8",
                     category=category, notes=notes)
        if kind == "beam":
            ent.snapshot = {m: encode_idx(self.ws.indices(m)) for m in members}
            if color is None:
                ent.color = self.ws.get(members[0]).color
            ent.log("promover", "desde capas: " + ", ".join(self.ws.get(m).name for m in members))
        else:
            ent.log("crear", "con: " + ", ".join(self.entities[m].name for m in members))
        self.entities[ent.id] = ent
        self._changed()
        return ent

    def promote(self, layer_ids: list[str], name: str | None = None) -> Entity:
        """Promoción: una o varias capas pasan a ser un haz."""
        name = name or f"Beam_{len(self.of_kind('beam')) + 1:02d}"
        return self.create("beam", name, layer_ids)

    def add_members(self, eid: str, members: list[str]) -> None:
        ent = self.get(eid)
        for m in members:
            if m not in ent.members:
                ent.members.append(m)
                if ent.kind == "beam":
                    ent.snapshot[m] = encode_idx(self.ws.indices(m))
        ent.log("añadir miembros", ", ".join(members))
        self._changed()

    def remove_members(self, eid: str, members: list[str]) -> None:
        ent = self.get(eid)
        ent.members = [m for m in ent.members if m not in members]
        for m in members:
            ent.snapshot.pop(m, None)
        ent.log("quitar miembros", ", ".join(members))
        self._changed()

    def delete(self, eid: str) -> None:
        users = [e.name for e in self.entities.values() if eid in e.members]
        if users:
            raise ValueError("La entidad se usa en: " + ", ".join(users))
        del self.entities[eid]
        self._changed()

    def update(self, eid: str, **props) -> None:
        ent = self.get(eid)
        for k, v in props.items():
            if k not in ("name", "color", "notes", "category", "params"):
                raise ValueError(f"Propiedad no válida {k}")
            setattr(ent, k, v)
        ent.log("propiedades", ", ".join(props))
        self._changed()

    # ------------------------------------------------------------ consulta
    def layer_ids(self, eid: str) -> list[str]:
        ent = self.get(eid)
        if ent.kind == "beam":
            return list(ent.members)
        out: list[str] = []
        for m in ent.members:
            for l in self.layer_ids(m):
                if l not in out:
                    out.append(l)
        return out

    def indices(self, eid: str) -> np.ndarray:
        ent = self.get(eid)
        parts = []
        if ent.kind == "beam":
            for m in ent.members:
                if m in self.ws.layers:
                    parts.append(self.ws.indices(m))
                elif m in ent.snapshot:
                    parts.append(decode_idx(ent.snapshot[m]))
        else:
            parts = [self.indices(m) for m in ent.members if m in self.entities]
        if not parts:
            return np.empty(0, dtype=np.int64)
        return np.unique(np.concatenate(parts))

    def genealogy(self, eid: str, depth: int = 0) -> list[str]:
        """Árbol de trazabilidad: de qué se compone la entidad hasta los PDWs."""
        ent = self.get(eid)
        pad = "    " * depth
        n = self.indices(eid).size
        lines = [f"{pad}{KINDS[ent.kind]} «{ent.name}» — {n} PDWs — creado por {ent.created_by} el {ent.created_at}"]
        if ent.category:
            lines.append(f"{pad}    categoría: {ent.category}")
        for k, v in ent.params.items():
            lines.append(f"{pad}    {k}: {v}")
        if ent.kind == "beam":
            for m in ent.members:
                if m in self.ws.layers:
                    lay = self.ws.get(m)
                    lines.append(f"{pad}    Capa «{lay.name}» ({lay.kind}) = {self.ws.describe_rule(lay)}")
                    for h in lay.history:
                        lines.append(f"{pad}        · {h['fecha']} {h['usuario']}: {h['op']} {h['detalle']}")
                    for dep in self._rule_sources(lay.id):
                        lines.append(f"{pad}        ← origen: «{dep}»")
                else:
                    snap = decode_idx(ent.snapshot.get(m, "")).size
                    lines.append(f"{pad}    Capa {m} (borrada; copia de {snap} PDWs en el haz)")
        else:
            for m in ent.members:
                if m in self.entities:
                    lines.extend(self.genealogy(m, depth + 1))
        for h in ent.history:
            lines.append(f"{pad}    · {h['fecha']} {h['usuario']}: {h['op']} {h['detalle']}")
        return lines

    def _rule_sources(self, lid: str) -> list[str]:
        lay = self.ws.get(lid)
        if lay.kind != "derived" or not lay.rule:
            return []
        ids = list(lay.rule.get("args", []))
        if lay.rule.get("base"):
            ids.append(lay.rule["base"])
        return [self.ws.layers[i].name for i in ids if i in self.ws.layers]

    # ---------------------------------------------------------- persistencia
    def to_dict(self) -> dict:
        return {"entities": [e.to_dict() for e in self.entities.values()]}

    def load_dict(self, d: dict) -> None:
        self.entities = {}
        for ed in d.get("entities", []):
            e = Entity.from_dict(ed)
            self.entities[e.id] = e
        self._changed()
