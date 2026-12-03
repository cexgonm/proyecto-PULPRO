"""Layer Workspace: sistema de capas para el desentrelazado de PDWs.

Inspirado en las capas de AutoCAD y en el documento "Arquitectura de Layer
Workspace y Signal Explorer para sistemas ELINT":

* La captura (RAW) nunca se modifica: una capa es un conjunto de índices.
* Tipos de capa:
    - ``raw``      : la captura completa (bloqueada, una sola).
    - ``residual`` : RAW menos todos los pulsos asignados a capas estáticas.
    - ``static``   : contiene una lista concreta de PDWs.
    - ``derived``  : contiene una regla (filtro o unión/intersección/diferencia
                     de otras capas) y se recalcula al cambiar sus orígenes.
* Controles como en CAD: visible (bombilla), congelada (sol: no se dibuja ni
  se puede seleccionar ni entra en el análisis), bloqueada (candado: se ve y se
  selecciona pero no se puede modificar) y capa actual.
* Cada capa guarda su historial de operaciones (trazabilidad) y el espacio de
  trabajo permite deshacer/rehacer.
"""
from __future__ import annotations

import base64
import copy
import getpass
import itertools
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime
from typing import Callable

import numpy as np

from pulpro.core import filters
from pulpro.core.pdw import SHORT, PDWSet

# Paleta pensada para fondo oscuro (como las pantallas de análisis ELINT).
PALETTE = [
    "#e6194b", "#3cb44b", "#4f8cff", "#f58231", "#c86bff", "#46f0f0", "#f032e6",
    "#bcf60c", "#fabebe", "#00b3b3", "#e6beff", "#d2a160", "#ffe119", "#ff7f7f",
    "#aaffc3", "#b5b53a", "#ffd8b1", "#7fa8ff", "#ffffff",
]
RAW_COLOR = "#8c8c8c"
RESIDUAL_COLOR = "#c8c8c8"
SYMBOLS = ["o", "s", "t", "d", "+", "x", "star", "t1", "h"]


def _now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _user() -> str:
    try:
        return getpass.getuser()
    except Exception:  # pragma: no cover - depende del sistema
        return "analista"


def _uniq(a: np.ndarray) -> np.ndarray:
    """Valores únicos ordenados de un vector de índices. Mucho más rápido que np.unique (que en
    numpy 2 usa tablas hash) con decenas de millones de índices, sobre todo si ya vienen ordenados."""
    a = np.asarray(a, dtype=np.int64).ravel()
    if a.size < 2:
        return a.copy()
    d = np.diff(a)
    if np.all(d > 0):
        return a.copy()
    a = np.sort(a, kind="stable") if not np.all(d >= 0) else a
    keep = np.empty(a.size, bool)
    keep[0] = True
    np.not_equal(a[1:], a[:-1], out=keep[1:])
    return a[keep]


def _as_idx(idx) -> np.ndarray:
    return _uniq(idx)


def encode_idx(idx: np.ndarray) -> str:
    return base64.b64encode(np.asarray(idx, dtype="<i4").tobytes()).decode("ascii")


def decode_idx(s: str) -> np.ndarray:
    if not s:
        return np.empty(0, dtype=np.int64)
    return np.frombuffer(base64.b64decode(s), dtype="<i4").astype(np.int64)


class LayerError(RuntimeError):
    pass


@dataclass
class Layer:
    id: str
    name: str
    kind: str = "static"                # raw | residual | static | derived
    indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    rule: dict | None = None            # solo capas derivadas
    color: str = "#4363d8"
    symbol: str = "o"
    size: int = 5
    alpha: float = 1.0
    visible: bool = True
    frozen: bool = False
    locked: bool = False
    priority: int = 0
    description: str = ""
    created_by: str = field(default_factory=_user)
    created_at: str = field(default_factory=_now)
    confidence: float | None = None
    history: list[dict] = field(default_factory=list)

    @property
    def is_system(self) -> bool:
        return self.kind in ("raw", "residual")

    @property
    def editable(self) -> bool:
        return self.kind == "static" and not self.locked

    def log(self, op: str, detail: str = "", user: str | None = None) -> None:
        self.history.append({"fecha": _now(), "usuario": user or _user(), "op": op, "detalle": detail})

    def to_dict(self) -> dict:
        d = asdict(self)
        d["indices"] = encode_idx(self.indices) if self.kind == "static" else ""
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Layer":
        d = dict(d)
        d["indices"] = decode_idx(d.get("indices", ""))
        return cls(**d)


class LayerWorkspace:
    """Espacio de trabajo de capas sobre una captura."""

    RAW_ID = "RAW"
    RESIDUAL_ID = "RESIDUAL"
    MAX_UNDO = 60

    def __init__(self, pdw: PDWSet, user: str | None = None):
        self.pdw = pdw
        self.user = user or _user()
        self.layers: dict[str, Layer] = {}
        self.current_id: str | None = None
        self._rev = 0
        self._cache: dict[str, tuple[int, np.ndarray]] = {}
        self._undo: list[dict] = []
        self._redo: list[dict] = []
        self._listeners: list[Callable[[], None]] = []
        self._palette = itertools.cycle(PALETTE)
        self._counter = 0
        raw = Layer(self.RAW_ID, "RAW (captura)", kind="raw", color=RAW_COLOR, locked=True,
                    size=4, priority=-100, description="Captura original. Nunca se modifica.")
        raw.log("crear", f"{len(pdw)} PDWs de {pdw.source or 'memoria'}", self.user)
        res = Layer(self.RESIDUAL_ID, "Residual", kind="residual", color=RESIDUAL_COLOR, locked=True,
                    visible=False, size=4, priority=-90,
                    description="PDWs aún no asignados a ninguna capa estática (RAW - asignados).")
        self.layers[raw.id] = raw
        self.layers[res.id] = res

    # ------------------------------------------------------------------ eventos
    def subscribe(self, fn: Callable[[], None]) -> None:
        self._listeners.append(fn)

    def _changed(self) -> None:
        self._rev += 1
        self._cache.clear()
        for fn in list(self._listeners):
            fn()

    # --------------------------------------------------------------- deshacer
    def _snapshot(self) -> dict:
        return {
            "layers": [copy.deepcopy(l) for l in self.layers.values()],
            "current": self.current_id,
            "counter": self._counter,
        }

    def _restore(self, snap: dict) -> None:
        self.layers = {l.id: l for l in snap["layers"]}
        self.current_id = snap["current"]
        self._counter = snap["counter"]

    def checkpoint(self) -> None:
        """Guarda el estado actual antes de una operación (para deshacer)."""
        self._undo.append(self._snapshot())
        if len(self._undo) > self.MAX_UNDO:
            self._undo.pop(0)
        self._redo.clear()

    def can_undo(self) -> bool:
        return bool(self._undo)

    def can_redo(self) -> bool:
        return bool(self._redo)

    def undo(self) -> None:
        if not self._undo:
            return
        self._redo.append(self._snapshot())
        self._restore(self._undo.pop())
        self._changed()

    def redo(self) -> None:
        if not self._redo:
            return
        self._undo.append(self._snapshot())
        self._restore(self._redo.pop())
        self._changed()

    # ---------------------------------------------------------------- consulta
    def __iter__(self):
        return iter(self.ordered())

    def ordered(self) -> list[Layer]:
        """Capas en orden de presentación (sistema primero, luego por prioridad)."""
        return sorted(self.layers.values(), key=lambda l: (0, l.priority) if l.is_system else (1, -l.priority))

    def user_layers(self) -> list[Layer]:
        return [l for l in self.layers.values() if not l.is_system]

    def get(self, lid: str) -> Layer:
        if lid not in self.layers:
            raise LayerError(f"No existe la capa {lid}")
        return self.layers[lid]

    def by_name(self, name: str) -> Layer | None:
        for l in self.layers.values():
            if l.name == name:
                return l
        return None

    @property
    def current(self) -> Layer | None:
        return self.layers.get(self.current_id) if self.current_id else None

    def set_current(self, lid: str | None) -> None:
        if lid is not None:
            lay = self.get(lid)
            if lay.frozen:
                raise LayerError("No se puede hacer actual una capa congelada")
        self.current_id = lid
        self._changed()

    def assigned(self) -> np.ndarray:
        parts = [l.indices for l in self.layers.values() if l.kind == "static" and l.indices.size]
        if not parts:
            return np.empty(0, dtype=np.int64)
        return _uniq(np.concatenate(parts))

    def indices(self, lid: str, _stack: tuple = ()) -> np.ndarray:
        """Índices (sobre RAW) de los PDWs de una capa."""
        lay = self.get(lid)
        if lay.kind == "static":
            return lay.indices
        hit = self._cache.get(lid)
        if hit and hit[0] == self._rev:
            return hit[1]
        if lid in _stack:
            raise LayerError("Dependencia circular entre capas derivadas: " + " -> ".join(_stack + (lid,)))
        n = len(self.pdw)
        if lay.kind == "raw":
            out = np.arange(n, dtype=np.int64)
        elif lay.kind == "residual":
            out = np.setdiff1d(np.arange(n, dtype=np.int64), self.assigned(), assume_unique=True)
        else:
            out = self._eval_rule(lay.rule or {}, _stack + (lid,))
        self._cache[lid] = (self._rev, out)
        return out

    def _eval_rule(self, rule: dict, stack: tuple) -> np.ndarray:
        op = rule.get("op")
        if op == "filter":
            base = rule.get("base")
            base_idx = self.indices(base, stack) if base else None
            return filters.evaluate(rule["expr"], self.pdw, base_idx)
        args = [self.indices(a, stack) for a in rule.get("args", [])]
        if not args:
            return np.empty(0, dtype=np.int64)
        if op == "union":
            return _uniq(np.concatenate(args))
        if op == "intersection":
            out = args[0]
            for a in args[1:]:
                out = np.intersect1d(out, a, assume_unique=True)
            return out
        if op == "difference":
            out = args[0]
            for a in args[1:]:
                out = np.setdiff1d(out, a, assume_unique=True)
            return out
        raise LayerError(f"Regla desconocida: {op}")

    def describe_rule(self, lay: Layer) -> str:
        if lay.kind == "raw":
            return "Captura completa"
        if lay.kind == "residual":
            return "RAW − asignados"
        if lay.kind == "static":
            return f"{lay.indices.size} PDWs"
        r = lay.rule or {}
        if r.get("op") == "filter":
            base = self.layers.get(r.get("base")) if r.get("base") else None
            return f"[{r['expr']}]" + (f" sobre {base.name}" if base else "")
        sym = {"union": " ∪ ", "intersection": " ∩ ", "difference": " − "}.get(r.get("op"), " ? ")
        names = [self.layers[a].name if a in self.layers else f"<{a} borrada>" for a in r.get("args", [])]
        return sym.join(names)

    def dependents(self, lid: str) -> list[Layer]:
        out = []
        for l in self.layers.values():
            r = l.rule or {}
            if l.kind == "derived" and (lid in r.get("args", []) or r.get("base") == lid):
                out.append(l)
        return out

    # ------------------------------------------------------------- creación
    def _new_id(self) -> str:
        self._counter += 1
        return f"L{self._counter:03d}-{uuid.uuid4().hex[:4]}"

    def _next_color(self) -> str:
        used = {l.color for l in self.layers.values()}
        for _ in range(len(PALETTE)):
            c = next(self._palette)
            if c not in used:
                return c
        return next(self._palette)

    def _add(self, lay: Layer, make_current: bool) -> Layer:
        lay.priority = max([l.priority for l in self.user_layers()] + [0]) + 1
        self.layers[lay.id] = lay
        if make_current:
            self.current_id = lay.id
        self._changed()
        return lay

    def new_static(self, name: str | None = None, idx=None, color: str | None = None,
                   description: str = "", make_current: bool = True, op: str = "crear",
                   detail: str = "") -> Layer:
        self.checkpoint()
        idx = _as_idx(idx if idx is not None else [])
        lay = Layer(self._new_id(), name or f"Capa_{self._counter + 1:02d}", kind="static",
                    indices=idx, color=color or self._next_color(), description=description,
                    created_by=self.user)
        lay.log(op, detail or f"{idx.size} PDWs", self.user)
        return self._add(lay, make_current)

    def new_derived(self, name: str, rule: dict, color: str | None = None,
                    description: str = "", make_current: bool = False) -> Layer:
        self.checkpoint()
        lay = Layer(self._new_id(), name, kind="derived", rule=dict(rule),
                    color=color or self._next_color(), description=description, created_by=self.user)
        self.layers[lay.id] = lay          # provisional para validar la regla
        try:
            self._cache.clear()
            self.indices(lay.id)
        except Exception:
            del self.layers[lay.id]
            self._undo.pop()
            raise
        del self.layers[lay.id]
        lay.log("crear derivada", self.describe_rule(lay), self.user)
        return self._add(lay, make_current)

    def new_from_filter(self, name: str, expr: str, base: str | None = None,
                        derived: bool = True, color: str | None = None) -> Layer:
        """Crea una capa a partir de un filtro (método 2 del documento de arquitectura)."""
        if derived:
            return self.new_derived(name, {"op": "filter", "expr": expr, "base": base}, color=color)
        base_idx = self.indices(base) if base else None
        idx = filters.evaluate(expr, self.pdw, base_idx)
        return self.new_static(name, idx, color=color, op="crear por filtro", detail=expr)

    def combine(self, op: str, ids: list[str], name: str | None = None, derived: bool = False) -> Layer:
        """Unión, intersección o diferencia de capas (resultado estático o derivado)."""
        if op not in ("union", "intersection", "difference"):
            raise LayerError(f"Operación desconocida {op}")
        if len(ids) < 2:
            raise LayerError("Se necesitan al menos dos capas")
        sym = {"union": "∪", "intersection": "∩", "difference": "−"}[op]
        auto = f" {sym} ".join(self.get(i).name for i in ids)
        if derived:
            return self.new_derived(name or auto, {"op": op, "args": list(ids)})
        idx = self._eval_rule({"op": op, "args": list(ids)}, ())
        return self.new_static(name or auto, idx, op=op, detail=auto)

    def duplicate(self, lid: str, name: str | None = None) -> Layer:
        src = self.get(lid)
        idx = self.indices(lid)
        lay = self.new_static(name or f"{src.name}_copia", idx, color=src.color,
                              description=src.description, op="copiar", detail=f"de {src.name}")
        return lay

    def materialize(self, lid: str) -> Layer:
        """Convierte una capa derivada (o RAW/Residual) en estática con sus PDWs actuales."""
        src = self.get(lid)
        idx = self.indices(lid)
        return self.new_static(f"{src.name}_fija", idx, op="materializar",
                               detail=f"de {src.name}: {self.describe_rule(src)}")

    # ---------------------------------------------------------- modificación
    def _editable(self, lid: str) -> Layer:
        lay = self.get(lid)
        if lay.kind != "static":
            raise LayerError(f"La capa {lay.name} no es estática y no admite cambios de PDWs")
        if lay.locked:
            raise LayerError(f"La capa {lay.name} está bloqueada")
        if lay.frozen:
            raise LayerError(f"La capa {lay.name} está congelada")
        return lay

    def add_to(self, lid: str, idx) -> int:
        lay = self._editable(lid)
        idx = _as_idx(idx)
        new = np.setdiff1d(idx, lay.indices, assume_unique=True)
        if new.size == 0:
            return 0
        self.checkpoint()
        lay = self.layers[lid]
        lay.indices = np.union1d(lay.indices, new)
        lay.log("añadir", f"+{new.size} PDWs", self.user)
        self._changed()
        return int(new.size)

    def remove_from(self, lid: str, idx) -> int:
        lay = self._editable(lid)
        idx = _as_idx(idx)
        gone = np.intersect1d(lay.indices, idx, assume_unique=True)
        if gone.size == 0:
            return 0
        self.checkpoint()
        lay = self.layers[lid]
        lay.indices = np.setdiff1d(lay.indices, gone, assume_unique=True)
        lay.log("eliminar", f"-{gone.size} PDWs", self.user)
        self._changed()
        return int(gone.size)

    def move(self, idx, dst: str, src: str | None = None) -> int:
        """Mueve PDWs a la capa destino.

        Si ``src`` es None se quitan de todas las capas estáticas editables
        (el pulso pasa a pertenecer solo a la capa destino).
        """
        dst_l = self._editable(dst)
        idx = _as_idx(idx)
        if idx.size == 0:
            return 0
        self.checkpoint()
        sources = [self.layers[src]] if src else [l for l in self.layers.values() if l.editable and l.id != dst]
        for s in sources:
            if s.id == dst or not s.editable:
                continue
            gone = np.intersect1d(s.indices, idx, assume_unique=True)
            if gone.size:
                s.indices = np.setdiff1d(s.indices, gone, assume_unique=True)
                s.log("mover (salida)", f"-{gone.size} PDWs a {dst_l.name}", self.user)
        dst_l = self.layers[dst]
        new = np.setdiff1d(idx, dst_l.indices, assume_unique=True)
        dst_l.indices = np.union1d(dst_l.indices, idx)
        dst_l.log("mover (entrada)", f"+{new.size} PDWs", self.user)
        self._changed()
        return int(idx.size)

    def merge(self, ids: list[str], name: str | None = None, delete_sources: bool = False) -> Layer:
        """Fusión: varias capas se convierten en una sola."""
        if len(ids) < 2:
            raise LayerError("Se necesitan al menos dos capas para fusionar")
        names = ", ".join(self.get(i).name for i in ids)
        idx = _uniq(np.concatenate([self.indices(i) for i in ids]))
        lay = self.new_static(name or "Fusión", idx, op="fusionar", detail=names)
        if delete_sources:
            for i in ids:
                l = self.get(i)
                if not l.is_system and not l.locked and not self.dependents(i):
                    del self.layers[i]
                    if self.current_id == i:
                        self.current_id = lay.id
            self._changed()
        return lay

    def split(self, lid: str, param: str, edges: list[float] | None = None, nclusters: int | None = None,
              local_dtoa: bool = True) -> list[Layer]:
        """División de una capa por intervalos de un descriptor o por agrupamiento 1-D."""
        src = self.get(lid)
        idx = self.indices(lid)
        if idx.size == 0:
            raise LayerError("La capa está vacía")
        vals = self.pdw.values(param, idx, local_dtoa=local_dtoa)
        groups: list[tuple[str, np.ndarray]] = []
        if edges:
            e = sorted(edges)
            bounds = [-np.inf] + e + [np.inf]
            for a, b in zip(bounds[:-1], bounds[1:]):
                m = (vals >= a) & (vals < b)
                if m.any():
                    label = f"{SHORT.get(param, param)}[{a:g},{b:g})"
                    groups.append((label, idx[m]))
        else:
            k = max(2, int(nclusters or 2))
            labels = _kmeans_1d(vals, k)
            for c in range(k):
                m = labels == c
                if m.any():
                    v = vals[m]
                    groups.append((f"{SHORT.get(param, param)}≈{np.median(v):.4g}", idx[m]))
        out = []
        self.checkpoint()
        for label, g in groups:
            lay = Layer(self._new_id(), f"{src.name}_{label}", kind="static", indices=_as_idx(g),
                        color=self._next_color(), created_by=self.user)
            lay.log("dividir", f"de {src.name} por {param}: {g.size} PDWs", self.user)
            lay.priority = max([l.priority for l in self.user_layers()] + [0]) + 1
            self.layers[lay.id] = lay
            out.append(lay)
        self._changed()
        return out

    def delete(self, lid: str) -> None:
        lay = self.get(lid)
        if lay.is_system:
            raise LayerError("Las capas RAW y Residual no se pueden borrar")
        if lay.locked:
            raise LayerError(f"La capa {lay.name} está bloqueada")
        deps = self.dependents(lid)
        if deps:
            raise LayerError("Hay capas derivadas que dependen de ella: " + ", ".join(d.name for d in deps))
        self.checkpoint()
        del self.layers[lid]
        if self.current_id == lid:
            self.current_id = None
        self._changed()

    def set_props(self, lid: str, **props) -> None:
        """Cambia propiedades visuales o de control de una capa."""
        lay = self.get(lid)
        allowed = {"name", "color", "symbol", "size", "alpha", "visible", "frozen", "locked",
                   "priority", "description", "confidence"}
        bad = set(props) - allowed
        if bad:
            raise LayerError("Propiedades no válidas: " + ", ".join(sorted(bad)))
        if lay.kind == "raw" and props.get("locked") is False:
            raise LayerError("La captura RAW siempre está bloqueada")
        if props.get("frozen") and self.current_id == lid:
            raise LayerError("No se puede congelar la capa actual (como en AutoCAD)")
        self.checkpoint()
        for k, v in props.items():
            setattr(lay, k, v)
        changed = ", ".join(f"{k}={v}" for k, v in props.items())
        if any(k in props for k in ("name", "locked", "frozen", "description", "confidence")):
            lay.log("propiedades", changed, self.user)
        self._changed()

    def set_rule(self, lid: str, rule: dict) -> None:
        lay = self.get(lid)
        if lay.kind != "derived":
            raise LayerError("Solo las capas derivadas tienen regla")
        if lay.locked:
            raise LayerError(f"La capa {lay.name} está bloqueada")
        old = lay.rule
        self.checkpoint()
        lay.rule = dict(rule)
        try:
            self._cache.clear()
            self.indices(lid)
        except Exception:
            lay.rule = old
            self._undo.pop()
            raise
        lay.log("cambiar regla", self.describe_rule(lay), self.user)
        self._changed()

    # ---------------------------------------------------------- selección
    def selectable_layers(self) -> list[Layer]:
        """Capas que se dibujan y admiten selección (visibles y no congeladas)."""
        return [l for l in self.ordered() if l.visible and not l.frozen]

    # --------------------------------------------------------- persistencia
    def to_dict(self) -> dict:
        return {
            "layers": [l.to_dict() for l in self.layers.values()],
            "current": self.current_id,
            "counter": self._counter,
            "user": self.user,
        }

    def load_dict(self, d: dict) -> None:
        self.layers = {}
        for ld in d.get("layers", []):
            lay = Layer.from_dict(ld)
            self.layers[lay.id] = lay
        if self.RAW_ID not in self.layers or self.RESIDUAL_ID not in self.layers:
            raise LayerError("El proyecto no contiene las capas de sistema")
        n = len(self.pdw)
        for lay in self.layers.values():
            if lay.kind == "static" and lay.indices.size and lay.indices.max() >= n:
                raise LayerError(f"La capa {lay.name} hace referencia a pulsos que no existen en la captura")
        self.current_id = d.get("current")
        self._counter = int(d.get("counter", len(self.layers)))
        self._undo.clear()
        self._redo.clear()
        self._changed()

    def export_layer(self, lid: str) -> dict:
        """Capa persistente independiente (fichero .layer)."""
        lay = self.get(lid)
        d = lay.to_dict()
        d["kind"] = "static" if lay.kind != "derived" else "derived"
        d["indices"] = encode_idx(self.indices(lid))
        d["_fuente"] = self.pdw.source
        d["_npdw"] = len(self.pdw)
        d["_toa"] = encode_toa(self.pdw.get("toa")[self.indices(lid)])
        return d

    def import_layer(self, d: dict) -> Layer:
        """Importa una capa .layer. Si la captura es otra, se asocia por TOA."""
        d = dict(d)
        same = d.get("_npdw") == len(self.pdw)
        idx = decode_idx(d.get("indices", ""))
        toas = decode_toa(d.get("_toa", ""))
        if not same or (idx.size and idx.max() >= len(self.pdw)):
            idx = match_toa(self.pdw.get("toa"), toas)
        if d.get("kind") == "derived" and d.get("rule", {}).get("op") == "filter":
            return self.new_derived(d["name"], {"op": "filter", "expr": d["rule"]["expr"], "base": None},
                                    color=d.get("color"))
        lay = self.new_static(d.get("name", "Importada"), idx, color=d.get("color"),
                              description=d.get("description", ""), op="importar",
                              detail=f"{idx.size} PDWs de {d.get('_fuente', '?')}")
        lay.history = list(d.get("history", [])) + lay.history
        return lay


def encode_toa(t: np.ndarray) -> str:
    return base64.b64encode(np.asarray(t, dtype="<f8").tobytes()).decode("ascii")


def decode_toa(s: str) -> np.ndarray:
    if not s:
        return np.empty(0)
    return np.frombuffer(base64.b64decode(s), dtype="<f8").copy()


def match_toa(toa: np.ndarray, wanted: np.ndarray, tol: float = 1e-6) -> np.ndarray:
    """Busca en ``toa`` (ordenado) los índices cuyos valores coinciden con ``wanted``."""
    if wanted.size == 0:
        return np.empty(0, dtype=np.int64)
    pos = np.clip(np.searchsorted(toa, wanted), 0, len(toa) - 1)
    pos2 = np.clip(pos - 1, 0, len(toa) - 1)
    best = np.where(np.abs(toa[pos] - wanted) <= np.abs(toa[pos2] - wanted), pos, pos2)
    ok = np.abs(toa[best] - wanted) <= tol * np.maximum(1.0, np.abs(wanted))
    return _uniq(best[ok])


def _kmeans_1d(v: np.ndarray, k: int, iters: int = 50) -> np.ndarray:
    """K-medias unidimensional sencillo y determinista (sin dependencias)."""
    v = np.asarray(v, dtype=float)
    finite = np.isfinite(v)
    labels = np.zeros(v.size, dtype=int)
    if finite.sum() == 0:
        return labels
    x = v[finite]
    cent = np.quantile(x, (np.arange(k) + 0.5) / k)
    for _ in range(iters):
        lab = np.argmin(np.abs(x[:, None] - cent[None, :]), axis=1)
        new = np.array([x[lab == c].mean() if np.any(lab == c) else cent[c] for c in range(k)])
        if np.allclose(new, cent):
            break
        cent = new
    order = np.argsort(cent)
    remap = np.empty(k, dtype=int)
    remap[order] = np.arange(k)
    labels[finite] = remap[lab]
    return labels
