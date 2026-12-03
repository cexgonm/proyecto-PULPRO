"""Patrón PRI precalculado por pulso (bloque PDW_PRI_PATTERN, TLV 0x0103, de NG-PDW).

Cada pulso puede llevar el patrón de PRI del emisor al que pertenece: PRI
mínima y máxima (µs), código de tipo y número de niveles. PULPRO lo obtiene:

* de los trenes que encuentra cualquier método de la ventana de PRI;
* calculándolo por capas (cada capa suele ser un emisor ya desentrelazado);
* del propio fichero, si es un NG-PDW que ya lo trae.

El tipo se clasifica con el análisis interpulso portado de SITRADISER
(``analysis.results.res_pri`` con clasificación robusta). Códigos (la TABLA 3
de los documentos NG habla de «fijo, jitter, stagger, dwell-switch» en 0–15;
la guía del programador fija 0 = fijo, 1 = jitter, 2 = stagger):
"""
from __future__ import annotations

import numpy as np

from pulpro.core.layers import decode_idx, encode_idx

PRI_TYPES = {0: "FIJA", 1: "JITTER", 2: "STAGGER", 3: "DWELL-SWITCH", 4: "ALEATORIA", 15: "DESCONOCIDA"}
_FROM_SITRA = {"CONSTANTE": 0, "JITTER": 1, "STAGGER": 2, "SWITCH": 3, "RANDOM": 4, "DESCONOCIDA": 15}


def _spurious_levels(levels: list[tuple[float, float]], tol: float = 0.015) -> list[float]:
    """Niveles debidos a pulsos perdidos: k·L (k ≥ 2) o L1 + L2, y mucho menos frecuentes que sus «padres»."""
    bad = []
    for v, p in levels:
        lower = [(u, q) for u, q in levels if u < v * 0.95 and q >= 2 * p]
        hit = any(round(v / u) >= 2 and abs(v - round(v / u) * u) <= tol * v for u, _ in lower)
        if not hit:
            hit = any(abs(v - (u1 + u2)) <= tol * v for i, (u1, _) in enumerate(lower) for u2, _ in lower[i:])
        if hit:
            bad.append(v)
    return bad


def pattern_from_toa(toa: np.ndarray) -> dict:
    """Patrón PRI de un tren (TOA en µs de un solo emisor), robusto frente a pulsos perdidos."""
    from pulpro.analysis.results import res_pri
    toa = np.sort(np.asarray(toa, dtype=float))
    d = np.diff(toa)
    if d.size < 2:
        v = float(d[0]) if d.size else np.nan
        return dict(pri_min=v, pri_max=v, code=15, count=1 if d.size else 0)
    # Los huecos largos (silencios de scan o de dwell, > 20 × DTOA mediana) no son PRI: fuera, y
    # resolución proporcional a la PRI para que el histograma no tenga millones de bins.
    med = float(np.median(d))
    if med <= 0:
        return dict(pri_min=0.0, pri_max=0.0, code=15, count=1)
    d = d[d <= 20 * med]
    if d.size < 2:
        return dict(pri_min=med, pri_max=med, code=15, count=1)
    toa = np.concatenate(([0.0], np.cumsum(d)))
    mx = float(d.max()) * 1.01 + 1
    res = max(1.0, mx / 20000)

    def classify(t):
        for esp in (5.0, 0.0):          # umbral de espúreos normal; 0 solo si no queda ningún nivel (PRI aleatoria)
            r = res_pri(t, dict(robust=True, Mx=mx, mn=0.0, esp=esp, res=res))
            if r.minimo is not None:
                return r
        return r

    r = classify(toa)
    bad = _spurious_levels(r.levels()) if r.minimo is not None else []
    if bad:
        keep = np.ones(d.size, bool)
        for v in bad:
            keep &= np.abs(d - v) > 0.015 * v
        if keep.sum() >= 3:
            r = classify(np.concatenate(([0.0], np.cumsum(d[keep]))))
    code = _FROM_SITRA.get(r.tipo, 15)
    if r.minimo is None:
        return dict(pri_min=float(np.min(d)), pri_max=float(np.max(d)), code=15, count=1)
    levels = r.levels()
    if code in (2, 3) and levels:
        lv = [v for v, _ in levels]
        if (max(lv) - min(lv)) / np.mean(lv) < 0.03:
            code = 1                    # niveles casi iguales: es un jitter partido en picos, no un switch
    count = len(levels) if code in (2, 3) else 1
    if code in (2, 3) and levels:
        lo, hi = min(v for v, _ in levels), max(v for v, _ in levels)
    else:
        lo, hi = float(r.minimo), float(r.maximo)
    return dict(pri_min=float(lo), pri_max=float(hi), code=int(code), count=int(min(count, 255)))


def group_candidates(candidates, tol_frac: float = 0.005, features=None, src_idx=None,
                     tol_pf: float = 20.0, tol_aoa: float = 5.0) -> list[list]:
    """Agrupa trenes con la misma PRI: un stagger aparece como varios trenes con la PRI de trama.

    Con ``features`` (dict pf/aoa de la captura) solo se agrupan trenes con PF y AOA compatibles,
    para no confundir un stagger con dos emisores iguales en distinta dirección.
    """
    def med(c, k):
        if features is None or k not in features or features[k] is None:
            return None
        return float(np.median(features[k][np.asarray(src_idx)[c.indices]]))

    groups: list[list] = []
    for c in sorted(candidates, key=lambda c: c.pri):
        if c.indices.size == 0:
            continue
        for g in groups:
            if abs(c.pri - g[0].pri) > tol_frac * g[0].pri:
                continue
            ok = True
            for k, tol in (("pf", tol_pf), ("aoa", tol_aoa)):
                a, b = med(c, k), med(g[0], k)
                if a is not None and b is not None and abs(a - b) > tol:
                    ok = False
            if ok:
                g.append(c)
                break
        else:
            groups.append([c])
    return groups


def pattern_from_stagger(trains_toa: list[np.ndarray], frame: float) -> dict | None:
    """Stagger a partir de varios trenes con la misma PRI de trama: niveles = desfases entre trenes."""
    if len(trains_toa) < 2 or not np.isfinite(frame) or frame <= 0:
        return None
    ph = []
    for t in trains_toa:
        x = np.mod(np.asarray(t, float), frame)
        ang = np.angle(np.mean(np.exp(2j * np.pi * x / frame)))          # media circular
        ph.append((ang / (2 * np.pi)) % 1.0 * frame)
    ph = np.sort(ph)
    levels = np.diff(np.concatenate((ph, [ph[0] + frame])))
    if levels.min() < 0.02 * frame:
        return None
    return dict(pri_min=float(levels.min()), pri_max=float(levels.max()), code=2, count=int(min(len(levels), 255)))


class PriPatterns:
    """Patrón PRI por pulso de la captura (índices RAW). Se guarda en el proyecto."""

    def __init__(self, n: int):
        self.n = n
        self.pri_min = np.full(n, np.nan)
        self.pri_max = np.full(n, np.nan)
        self.code = np.full(n, -1, dtype=np.int16)
        self.count = np.zeros(n, dtype=np.int16)
        self.origin = np.full(n, -1, dtype=np.int32)
        self.origins: list[str] = []

    # ------------------------------------------------------------ asignación
    def assign(self, idx, pat: dict, origin: str, only_free: bool = False) -> int:
        idx = np.asarray(idx, dtype=np.int64)
        if only_free:
            idx = idx[self.code[idx] < 0]
        if idx.size == 0:
            return 0
        if origin not in self.origins:
            self.origins.append(origin)
        self.pri_min[idx] = pat["pri_min"]
        self.pri_max[idx] = pat["pri_max"]
        self.code[idx] = pat["code"]
        self.count[idx] = pat["count"]
        self.origin[idx] = self.origins.index(origin)
        return int(idx.size)

    def assign_candidates(self, src_idx: np.ndarray, toa_all: np.ndarray, candidates, origin: str,
                          only_free: bool = False, features: dict | None = None) -> list[tuple[dict, int]]:
        """Asigna a los pulsos de cada grupo de trenes (misma PRI) su patrón calculado."""
        out = []
        src_idx = np.asarray(src_idx)
        for g in group_candidates(candidates, features=features, src_idx=src_idx):
            raw = np.unique(np.concatenate([src_idx[c.indices] for c in g]))
            pat = None
            if len(g) > 1:
                pat = pattern_from_stagger([toa_all[src_idx[c.indices]] for c in g], float(np.mean([c.pri for c in g])))
            if pat is None:
                pat = pattern_from_toa(toa_all[raw])
            pat["pri_ref"] = float(np.mean([c.pri for c in g]))
            out.append((pat, self.assign(raw, pat, f"{origin} · PRI {pat['pri_ref']:.2f} µs", only_free)))
        return out

    def assign_layers(self, prj, layer_ids: list[str], only_free: bool = True) -> list[tuple[str, dict, int]]:
        toa = prj.pdw.get("toa")
        out = []
        for lid in layer_ids:
            idx = prj.ws.indices(lid)
            if idx.size < 3:
                continue
            pat = pattern_from_toa(toa[idx])
            name = prj.ws.get(lid).name
            out.append((name, pat, self.assign(idx, pat, f"capa «{name}»", only_free)))
        return out

    def clear(self, idx=None) -> None:
        sel = slice(None) if idx is None else np.asarray(idx, dtype=np.int64)
        self.pri_min[sel] = np.nan
        self.pri_max[sel] = np.nan
        self.code[sel] = -1
        self.count[sel] = 0
        self.origin[sel] = -1

    # ------------------------------------------------------------- consulta
    @property
    def assigned(self) -> np.ndarray:
        return self.code >= 0

    def n_assigned(self) -> int:
        return int(np.count_nonzero(self.assigned))

    def arrays(self) -> dict | None:
        """Arrays completos para los escritores (None si no hay nada asignado)."""
        if not self.assigned.any():
            return None
        return dict(pri_min=self.pri_min, pri_max=self.pri_max, pri_tipo=self.code.astype(float),
                    pri_n=self.count.astype(float))

    def groups(self) -> list[dict]:
        """Resumen: un elemento por combinación de origen y valores."""
        out = []
        keys = np.stack([self.origin, self.code, np.nan_to_num(self.pri_min, nan=-1), np.nan_to_num(self.pri_max, nan=-1),
                         self.count], axis=1)
        sel = self.assigned
        if not sel.any():
            return out
        uniq, inv = np.unique(keys[sel], axis=0, return_inverse=True)
        idx_all = np.nonzero(sel)[0]
        for k, row in enumerate(uniq):
            idx = idx_all[inv.ravel() == k]
            o, c, lo, hi, cnt = row
            out.append(dict(origen=self.origins[int(o)] if o >= 0 else "fichero", tipo=PRI_TYPES.get(int(c), str(int(c))),
                            code=int(c), pri_min=float(lo), pri_max=float(hi), niveles=int(cnt), idx=idx))
        return out

    # ------------------------------------------------------------ persistencia
    def to_dict(self) -> dict:
        return {"grupos": [dict(origen=g["origen"], code=g["code"], pri_min=g["pri_min"], pri_max=g["pri_max"],
                                niveles=g["niveles"], idx=encode_idx(g["idx"])) for g in self.groups()]}

    def load_dict(self, d: dict) -> None:
        for g in (d or {}).get("grupos", []):
            idx = decode_idx(g["idx"])
            idx = idx[idx < self.n]
            self.assign(idx, dict(pri_min=g["pri_min"], pri_max=g["pri_max"], code=g["code"], count=g["niveles"]),
                        g["origen"])

    def load_from_pdw(self, pdw) -> int:
        """Patrones que ya traía el fichero (NG-PDW con PDW_PRI_PATTERN o .mcm de PULPRO)."""
        if not pdw.has("pri_tipo"):
            return 0
        code = np.asarray(pdw.get("pri_tipo"))
        ok = np.isfinite(code) & (code >= 0)
        if not ok.any():
            return 0
        self.pri_min[ok] = pdw.get("pri_min")[ok] if pdw.has("pri_min") else np.nan
        self.pri_max[ok] = pdw.get("pri_max")[ok] if pdw.has("pri_max") else np.nan
        self.code[ok] = code[ok].astype(np.int16)
        self.count[ok] = (pdw.get("pri_n")[ok] if pdw.has("pri_n") else 1).astype(np.int16)
        if "fichero" not in self.origins:
            self.origins.append("fichero")
        self.origin[ok] = self.origins.index("fichero")
        return int(ok.sum())
