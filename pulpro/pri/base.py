"""Infraestructura común de los algoritmos de cálculo de PRI.

Contiene:
* ``Param`` / ``AlgorithmInfo``: descripción de parámetros y ficha técnica
  (qué aporta y qué empeora frente a los demás métodos).
* ``PriCandidate`` / ``PriResult``: resultado normalizado de cualquier método.
* La búsqueda secuencial de SITRADISER (``pri_star``, ``pri_saca``,
  ``pri_sup``) portada desde MATLAB, que el resto de métodos usa para extraer
  el tren de pulsos una vez descubierto el PRI.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np


# ----------------------------------------------------------------- fichas
@dataclass
class Param:
    key: str
    label: str
    default: float | int | bool
    minimum: float = 0.0
    maximum: float = 1e9
    step: float = 1.0
    decimals: int = 0
    kind: str = "float"           # float | int | bool
    help: str = ""


@dataclass
class AlgorithmInfo:
    key: str
    name: str
    family: str
    discovers: bool                 # ¿descubre el PRI sin conocerlo?
    complexity: str
    summary: str
    gains: list[str]                # qué aporta frente a los demás
    losses: list[str]               # qué empeora frente a los demás
    best_for: str
    origin: str
    references: list[str] = field(default_factory=list)
    params: list[Param] = field(default_factory=list)
    # Valoración 0-5 para la tabla comparativa.
    ratings: dict[str, int] = field(default_factory=dict)


RATING_KEYS = [
    ("precision", "Precisión"),
    ("velocidad", "Velocidad"),
    ("perdidas", "Pérdidas"),
    ("jitter", "Jitter"),
    ("armonicos", "Armónicos"),
    ("densidad", "Entrelazado denso"),
    ("autonomia", "Sin PRI previo"),
]


@dataclass
class PriCandidate:
    pri: float                       # PRI refinado (µs)
    n_pulses: int = 0
    indices: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.int64))
    score: float = 0.0
    pri_peak: float | None = None    # valor del pico antes de refinar
    jitter_pct: float | None = None
    coverage: float | None = None    # pulsos encontrados / pulsos esperados en su intervalo
    note: str = ""


@dataclass
class Spectrum:
    """Curva que el método quiere mostrar (histograma, transformada...)."""
    x: np.ndarray
    y: np.ndarray
    label: str
    threshold: np.ndarray | None = None
    kind: str = "bars"               # bars | line | scatter
    xlabel: str = "PRI (µs)"
    ylabel: str = ""


@dataclass
class PriResult:
    algorithm: str
    candidates: list[PriCandidate] = field(default_factory=list)
    spectra: list[Spectrum] = field(default_factory=list)
    log: list[str] = field(default_factory=list)
    elapsed: float = 0.0
    n_input: int = 0
    params: dict = field(default_factory=dict)
    per_pulse: dict[str, np.ndarray] = field(default_factory=dict)

    @property
    def explained(self) -> int:
        if not self.candidates:
            return 0
        parts = [c.indices for c in self.candidates if c.indices.size]
        return int(np.unique(np.concatenate(parts)).size) if parts else 0

    def summary(self) -> dict:
        return {
            "algoritmo": self.algorithm,
            "pulsos": self.n_input,
            "tiempo_s": round(self.elapsed, 4),
            "pris": [round(c.pri, 4) for c in self.candidates],
            "pulsos_por_pri": [c.n_pulses for c in self.candidates],
            "explicados": self.explained,
            "parametros": self.params,
        }


@dataclass
class Algorithm:
    info: AlgorithmInfo
    run_fn: Callable[[np.ndarray, dict], PriResult]

    def defaults(self) -> dict:
        return {p.key: p.default for p in self.info.params}

    def run(self, toa: np.ndarray, params: dict | None = None) -> PriResult:
        p = self.defaults()
        if params:
            p.update({k: v for k, v in params.items() if k in p})
        toa = np.asarray(toa, dtype=float)
        if toa.size and np.any(np.diff(toa) < 0):
            raise ValueError("Los TOA deben estar ordenados")
        t0 = time.perf_counter()
        res = self.run_fn(toa, p)
        res.elapsed = time.perf_counter() - t0
        res.algorithm = self.info.name
        res.n_input = int(toa.size)
        res.params = p
        return res


REGISTRY: dict[str, Algorithm] = {}


def register(info: AlgorithmInfo):
    def deco(fn):
        REGISTRY[info.key] = Algorithm(info, fn)
        return fn
    return deco


# ------------------------------------------------- búsqueda secuencial (MATLAB)
def pri_star(toa: np.ndarray, pri: float, tol: float, c_min: int = 5) -> int | None:
    """Primer pulso de un tren con al menos ``c_min`` coincidencias (pri_star.m).

    Traducción directa del algoritmo de SITRADISER (índices base 0).
    """
    L = toa.size
    mn, mx, c = 0, 0, 1
    while mn <= L - c_min and mx < L - 1:
        mx += 1
        err = toa[mx] - toa[mn] - pri * c
        if err < -tol:
            continue                         # buscamos sincronismo
        elif err > tol:
            c = 1                            # perdemos sincronismo
            mn = mx
        elif c == c_min - 1:
            return mn                        # sincronismo encontrado
        else:
            c += 1
    return None


def pri_saca(toa: np.ndarray, pri: float, tol: float, c_min: int = 5, d_max: int = 3) -> np.ndarray:
    """Extrae los pulsos de un tren de PRI constante (pri_saca.m).

    Parámetros como en SITRADISER:
        tol   tolerancia T (µs)
        c_min C, pulsos coincidentes para iniciar un tren
        d_max D, PRIs perdidos consecutivos admitidos antes de resincronizar

    Diferencia con el original: cuando dos pulsos caen dentro de la
    tolerancia se elige el más próximo al instante esperado (en el MATLAB el
    bucle de refinado comparaba el mismo pulso consigo mismo y nunca avanzaba).
    """
    toa = np.asarray(toa, dtype=float)
    L = toa.size
    if L < max(2, c_min) or pri <= 0:
        return np.empty(0, dtype=np.int64)
    n0 = pri_star(toa, pri, tol, c_min)
    if n0 is None:
        return np.empty(0, dtype=np.int64)
    nd = [n0]
    mn, mx, d = n0, n0 + 1, 1
    while mx < L:
        err0 = toa[mx] - toa[mn] - pri * d
        if err0 < -tol:
            mx += 1
        elif err0 > tol:
            d += 1
            if d > d_max:
                rel = pri_star(toa[mn + 1:], pri, tol, c_min)
                if rel is None:
                    break
                mn = mn + 1 + rel
                nd.append(mn)
                mx = mn + 1
                d = 1
        else:
            best = mx
            while best + 1 < L:
                e1 = toa[best + 1] - toa[mn] - pri * d
                if abs(e1) < tol and abs(e1) < abs(toa[best] - toa[mn] - pri * d):
                    best += 1
                else:
                    break
            nd.append(best)
            mn, mx, d = best, best + 1, 1
    return np.unique(np.asarray(nd, dtype=np.int64))


def pri_sup(toa_orig: np.ndarray, toa_det: np.ndarray) -> np.ndarray:
    """Índices de ``toa_orig`` que contienen ``toa_det`` (pri_sup.m)."""
    pos = np.searchsorted(toa_orig, toa_det)
    pos = np.clip(pos, 0, toa_orig.size - 1)
    return pos[np.isclose(toa_orig[pos], toa_det)]


# ---------------------------------------------------------------- utilidades
def refine_train(toa: np.ndarray, idx: np.ndarray, pri: float) -> tuple[float, float, float]:
    """Ajuste lineal t = t0 + PRI·k del tren extraído.

    Devuelve (PRI refinado, jitter en % del PRI, cobertura).
    """
    t = toa[idx]
    if t.size < 3:
        return pri, float("nan"), float("nan")
    k = np.round((t - t[0]) / pri)
    if np.ptp(k) == 0:
        return pri, float("nan"), float("nan")
    A = np.vstack([k, np.ones_like(k)]).T
    (p, t0), *_ = np.linalg.lstsq(A, t, rcond=None)
    resid = t - (t0 + p * k)
    jitter = float(np.std(resid) / p * 100) if p > 0 else float("nan")
    expected = k[-1] - k[0] + 1
    coverage = float(t.size / expected) if expected > 0 else float("nan")
    return float(p), jitter, coverage


def make_candidate(toa: np.ndarray, idx: np.ndarray, pri_peak: float, note: str = "",
                   score: float | None = None) -> PriCandidate:
    pri, jit, cov = refine_train(toa, idx, pri_peak)
    return PriCandidate(pri=pri, n_pulses=int(idx.size), indices=idx, pri_peak=pri_peak,
                        jitter_pct=jit, coverage=cov, note=note,
                        score=float(idx.size if score is None else score))


def level_differences(toa: np.ndarray, level: int) -> np.ndarray:
    """Diferencias de orden ``level``: t[n+level] - t[n]."""
    if toa.size <= level:
        return np.empty(0)
    return toa[level:] - toa[:-level]


def histogram(d: np.ndarray, pri_min: float, pri_max: float, nbins: int) -> tuple[np.ndarray, np.ndarray, float]:
    edges = np.linspace(pri_min, pri_max, int(nbins) + 1)
    h, _ = np.histogram(d, bins=edges)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return centers, h.astype(float), float(edges[1] - edges[0])


def find_peaks_above(x: np.ndarray, h: np.ndarray, th: np.ndarray | float) -> list[tuple[float, float]]:
    """Picos (centro ponderado, altura) de los tramos de ``h`` por encima de ``th``."""
    above = h > th
    if not np.any(above):
        return []
    peaks = []
    i, n = 0, h.size
    while i < n:
        if above[i]:
            j = i
            while j + 1 < n and above[j + 1]:
                j += 1
            lo, hi = max(i - 1, 0), min(j + 1, n - 1)
            seg = slice(lo, hi + 1)
            w = h[seg]
            k = i + int(np.argmax(h[i:j + 1]))
            xc = float(np.sum(x[seg] * w) / np.sum(w)) if np.sum(w) > 0 else float(x[k])
            peaks.append((xc, float(h[k])))
            i = j + 1
        else:
            i += 1
    return peaks


def is_multiple(value: float, of: float, tol_frac: float, kmax: int = 6) -> int:
    """Si ``value`` ≈ k·``of`` (k = 2..kmax) devuelve k; si no, 0."""
    if of <= 0:
        return 0
    k = round(value / of)
    if 2 <= k <= kmax and abs(value - k * of) <= tol_frac * k * of:
        return int(k)
    return 0


def iterative_extract(toa: np.ndarray, pris: list[float], tol_frac: float, tol_abs: float,
                      c_min: int, d_max: int, min_pulses: int, repeat: bool = True,
                      log: list[str] | None = None) -> list[PriCandidate]:
    """Extrae sucesivamente los trenes de una lista de PRIs (pri_saca + pri_sup).

    Con ``repeat`` se vuelve a buscar el mismo PRI tras extraerlo, para
    separar varios emisores con el mismo PRI.
    """
    remaining = np.arange(toa.size)
    out: list[PriCandidate] = []
    for pri in pris:
        while remaining.size >= max(c_min, 2):
            T = max(tol_frac * pri, tol_abs)
            loc = pri_saca(toa[remaining], pri, T, c_min, d_max)
            if loc.size < min_pulses:
                if log is not None:
                    log.append(f"PRI {pri:.3f}: tren insuficiente ({loc.size} pulsos)")
                break
            # Segunda pasada con el PRI refinado por ajuste lineal del tren.
            p2, _, _ = refine_train(toa[remaining], loc, pri)
            if np.isfinite(p2) and abs(p2 - pri) > 1e-9 * pri:
                loc2 = pri_saca(toa[remaining], p2, max(tol_frac * p2, tol_abs), c_min, d_max)
                if loc2.size > loc.size:
                    loc = loc2
            idx = remaining[loc]
            cand = make_candidate(toa, idx, pri)
            out.append(cand)
            if log is not None:
                log.append(f"PRI {pri:.3f} → {cand.pri:.4f} µs, {idx.size} pulsos, jitter {cand.jitter_pct:.2f} %")
            remaining = np.setdiff1d(remaining, idx, assume_unique=True)
            if not repeat:
                break
    annotate_same_pri(out, tol_frac if tol_frac > 0 else 0.01)
    return out


def annotate_same_pri(cands: list[PriCandidate], tol_frac: float) -> None:
    """Marca trenes con el mismo PRI y desfasados (posible stagger o emisores gemelos)."""
    groups: list[list[PriCandidate]] = []
    for c in cands:
        for g in groups:
            if abs(c.pri - g[0].pri) <= tol_frac * g[0].pri:
                g.append(c)
                break
        else:
            groups.append([c])
    for g in groups:
        if len(g) > 1:
            for c in g:
                extra = f"{len(g)} trenes con PRI ≈ {g[0].pri:.2f}: posible stagger (PRI de trama) o emisores iguales"
                c.note = (c.note + "; " if c.note else "") + extra


def erlang_background(centers: np.ndarray, bw: float, E: int, rate: float, levels: list[int]) -> np.ndarray:
    """Cuentas esperadas por bin de las diferencias de orden c si los pulsos fueran Poisson.

    Para un flujo de Poisson de tasa ρ la diferencia de orden c sigue una
    distribución de Erlang(c, ρ). Es el "fondo" que producen los pulsos no
    relacionados; los PRIs reales destacan sobre él.
    """
    import math
    out = np.zeros_like(centers, dtype=float)
    tau = np.maximum(centers, 1e-12)
    for c in levels:
        logpdf = c * np.log(rate) + (c - 1) * np.log(tau) - rate * tau - math.lgamma(c)
        out += max(E - c, 0) * bw * np.exp(logpdf)
    return out


def pulse_rate(toa: np.ndarray) -> float:
    if toa.size < 2 or toa[-1] <= toa[0]:
        return 1.0
    return (toa.size - 1) / (toa[-1] - toa[0])
