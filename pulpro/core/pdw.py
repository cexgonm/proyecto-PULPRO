"""Conjunto de descriptores de pulso (PDW).

Principio 1 de la arquitectura Layer Workspace: los datos originales nunca se
modifican. ``PDWSet`` guarda los descriptores como arrays de solo lectura y
todas las capas trabajan con índices sobre él.

Unidades (las mismas que SITRADISER):
    toa  µs      pa  V        pw  µs
    pf   MHz     aoa grados   ttc código   pbw MHz
    mop  código de modulación intrapulso (MOP)

MOP usa los mismos códigos que SITRADISER muestra para ``floor(ttc/10)``:
-1 desconocido, 0 espurio, 1 CW (sin modulación), 2 fase, 3 frecuencia.
Si el fichero trae una variable ``mop`` se usa tal cual; si no, se deriva de TTC.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# Descriptores que puede contener un fichero .mcm, en orden de presentación.
PARAMS = ("toa", "pa", "pw", "pf", "aoa", "ttc", "pbw", "mop", "snr", "chan", "imod",
          "pri_min", "pri_max", "pri_tipo", "pri_n", "pri_fl", "pri_fl_conf", "pri_fl_flags")

# Descriptores opcionales que no existen en SITRADISER: solo se graban en el .mcm si la captura los trae
# (vienen de los formatos GPF y NG-PDW).
OPTIONAL = ("mop", "snr", "chan", "imod", "pri_min", "pri_max", "pri_tipo", "pri_n", "pri_fl", "pri_fl_conf",
            "pri_fl_flags")

# Descriptores derivados que se calculan a partir de los anteriores.
DERIVED = ("dtoa", "npulso")

LABELS = {
    "toa": "TOA (µs)",
    "dtoa": "DTOA (µs)",
    "pa": "PA (V)",
    "pw": "PW (µs)",
    "pf": "PF (MHz)",
    "aoa": "AOA (º)",
    "ttc": "TTC",
    "pbw": "PBW (MHz)",
    "mop": "MOP",
    "snr": "SNR (dB)",
    "chan": "Canal RF",
    "imod": "Cód. modulación receptor",
    "pri_min": "PRI mín. precalc. (µs)",
    "pri_max": "PRI máx. precalc. (µs)",
    "pri_tipo": "Tipo PRI precalc.",
    "pri_n": "Niveles PRI precalc.",
    "pri_fl": "PRI first-look (µs)",
    "pri_fl_conf": "Confianza PRI first-look",
    "pri_fl_flags": "Estado PRI first-look",
    "npulso": "Nº pulso",
}

SHORT = {
    "toa": "TOA", "dtoa": "DTOA", "pa": "PA", "pw": "PW", "pf": "PF",
    "aoa": "AOA", "ttc": "TTC", "pbw": "PBW", "mop": "MOP", "snr": "SNR", "chan": "CANAL", "imod": "IMOD", "pri_min": "PRImin", "pri_max": "PRImax",
    "pri_tipo": "PRItipo", "pri_n": "PRIn", "pri_fl": "PRIfl", "pri_fl_conf": "PRIflConf",
    "pri_fl_flags": "PRIflEst",
    "npulso": "NPulso",
}

# Códigos de MOP (= floor(ttc/10) en SITRADISER).
MOP_CODES = {-1: "¿?", 0: "ESP", 1: "CW", 2: "FASE", 3: "FREC"}


def dtoa_of(toa: np.ndarray) -> np.ndarray:
    """DTOA con la misma convención que SITRADISER: ``[diff(toa(1:2)) diff(toa)]``.

    El primer pulso recibe la misma diferencia que el segundo para que el
    vector tenga la misma longitud que ``toa``.
    """
    toa = np.asarray(toa, dtype=float)
    if toa.size == 0:
        return np.empty(0)
    if toa.size == 1:
        return np.zeros(1)
    d = np.diff(toa)
    return np.concatenate(([d[0]], d))


@dataclass
class PDWSet:
    """Captura original de PDWs (RAW). Inmutable."""

    data: dict[str, np.ndarray]
    info: dict = field(default_factory=dict)
    source: str = ""

    def __post_init__(self) -> None:
        if "toa" not in self.data or self.data["toa"] is None:
            raise ValueError("Un conjunto de PDWs necesita al menos TOA")
        n = len(self.data["toa"])
        clean: dict[str, np.ndarray] = {}
        for k in PARAMS:
            v = self.data.get(k)
            if v is None:
                continue
            v = np.asarray(v).ravel()
            # float32 se conserva (la mitad de memoria en capturas de decenas de millones de pulsos);
            # el TOA siempre en float64 por resolución
            v = v.astype(np.float32 if (v.dtype == np.float32 and k != "toa") else np.float64, copy=False)
            if v.size == 0:
                continue
            if v.size != n:
                raise ValueError(f"El descriptor {k} tiene {v.size} valores y TOA tiene {n}")
            if np.all(np.isnan(v)):
                continue
            v = v.copy()
            v.setflags(write=False)
            clean[k] = v
        self.data = clean
        dt = dtoa_of(clean["toa"])
        dt.setflags(write=False)
        self._dtoa = dt
        self._npulso = None                       # se crea al pedirlo (ahorra memoria con capturas enormes)
        self._mop = None
        if "mop" in clean:
            self._mop = clean["mop"]
        elif "ttc" in clean:
            m = np.floor(clean["ttc"] / 10.0)
            m.setflags(write=False)
            self._mop = m

    # ------------------------------------------------------------------
    def __len__(self) -> int:
        return len(self.data["toa"])

    @property
    def n(self) -> int:
        return len(self)

    def has(self, name: str) -> bool:
        if name == "mop":
            return self._mop is not None
        return name in DERIVED or name in self.data

    @property
    def mop_derived(self) -> bool:
        """True si MOP se ha calculado a partir de TTC (el fichero no trae ``mop``)."""
        return self._mop is not None and "mop" not in self.data

    def available(self) -> list[str]:
        """Descriptores disponibles (incluidos los derivados)."""
        out = [k for k in PARAMS if k in self.data and k != "mop"]
        out.insert(1, "dtoa")
        if self._mop is not None:
            out.append("mop")
        out.append("npulso")
        return out

    def get(self, name: str) -> np.ndarray:
        if name == "dtoa":
            return self._dtoa
        if name == "npulso":
            if self._npulso is None:
                npul = np.arange(1, len(self) + 1, dtype=float)
                npul.setflags(write=False)
                self._npulso = npul
            return self._npulso
        if name == "mop" and self._mop is not None:
            return self._mop
        if name not in self.data:
            raise KeyError(f"El fichero no contiene el descriptor {name}")
        return self.data[name]

    def values(self, name: str, idx: np.ndarray | None = None, local_dtoa: bool = False) -> np.ndarray:
        """Valores de un descriptor para un subconjunto de pulsos.

        Con ``local_dtoa`` la DTOA se calcula dentro del subconjunto (útil para
        ver el PRI de una capa ya desentrelazada) en lugar de sobre la captura.
        """
        if idx is None:
            return self.get(name)
        if name == "dtoa" and local_dtoa:
            return dtoa_of(self.get("toa")[idx])
        return self.get(name)[idx]

    def subset(self, idx: np.ndarray) -> dict[str, np.ndarray]:
        idx = np.asarray(idx, dtype=int)
        return {k: v[idx] for k, v in self.data.items()}

    def stats(self, idx: np.ndarray | None = None, local_dtoa: bool = True) -> dict[str, dict[str, float]]:
        """Estadísticos básicos de cada descriptor."""
        out: dict[str, dict[str, float]] = {}
        for name in self.available():
            if name in ("npulso",):
                continue
            v = self.values(name, idx, local_dtoa=local_dtoa)
            v = v[np.isfinite(v)]
            if v.size == 0:
                continue
            out[name] = {
                "n": float(v.size),
                "media": float(np.mean(v)),
                "desv": float(np.std(v)),
                "min": float(np.min(v)),
                "max": float(np.max(v)),
                "mediana": float(np.median(v)),
            }
        return out
