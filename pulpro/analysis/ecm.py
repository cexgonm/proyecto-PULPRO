"""Análisis de contramedidas (carpetas ecm/ y coverpulse/ de SITRADISER).

RGPO (Range Gate Pull-Off): el perturbador repite cada pulso con un retardo
que crece de forma parabólica y luego lineal. Agrupando pulso real + falso
(``grp_det``) y representando el retardo frente al TOA se ajusta una parábola
que da aceleración, velocidad y distancia simuladas.

Cover pulse: el perturbador emite pulsos más anchos que tapan los de la
amenaza; se separan por un umbral de PW y se estudian las secuencias.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from pulpro.analysis.groups import Groups, grp_cod, grp_det

C = 3e8


# ------------------------------------------------------------------- RGPO
@dataclass
class RgpoData:
    groups: Groups
    pulses: np.ndarray        # índices de los pulsos en grupos (np en el original)
    toa_ecm: np.ndarray       # TOA del primer pulso del grupo, por pulso
    dtoa_ecm: np.ndarray      # retardo del pulso respecto al primero del grupo
    look_through: np.ndarray  # índices de pulsos fuera de grupos


def rgpo_detect(toa: np.ndarray, window: float) -> RgpoData:
    toa = np.asarray(toa, dtype=float)
    g = grp_det(toa, window)
    cod, _ = grp_cod(toa, g)
    pul = g.pulses()
    lt = np.setdiff1d(np.arange(toa.size), pul)
    if cod.size == 0:
        cod = np.empty((0, 2))
    return RgpoData(g, pul, cod[:, 0], cod[:, 1], lt)


@dataclass
class RgpoFit:
    aceleracion: float      # m/s²
    velocidad: float        # m/s
    distancia: float        # km
    poly: np.ndarray        # polinomio en µs (sobre x - mín(x))
    x: np.ndarray
    y: np.ndarray
    n: int


def est_par_rgpo(X: np.ndarray, Y: np.ndarray, x1, y1, x2, y2) -> RgpoFit | None:
    """Ajuste parabólico dentro del marco (x1,y1)-(x2,y2) (est_par_rgpo.m)."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n = (X >= min(x1, x2)) & (X <= max(x1, x2)) & (Y >= min(y1, y2)) & (Y <= max(y1, y2))
    if n.sum() < 3:
        return None
    xs, ys = X[n], Y[n]
    mX, mY = xs.min(), ys.min()
    P = np.polyfit(xs - mX, ys - mY, 2)
    order = np.argsort(xs)
    Sx = xs[order]
    Sy = np.polyval(P, Sx - mX) + mY
    return RgpoFit(aceleracion=C * P[0] * 1e6, velocidad=C * P[1] / 2,
                   distancia=C * max(y1, y2) * 1e-9 / 2, poly=P, x=Sx, y=Sy, n=int(n.sum()))


def gen_par_rgpo(acel: float, vel: float, X: np.ndarray, Y: np.ndarray, x1, y1, x2, y2):
    """Curva teórica para una aceleración y velocidad dadas (gen_par_rgpo.m)."""
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    n = (X >= min(x1, x2)) & (X <= max(x1, x2)) & (Y >= min(y1, y2)) & (Y <= max(y1, y2))
    if not n.any():
        return np.empty(0), np.empty(0)
    xs = np.sort(X[n])
    mX, mY = xs.min(), Y[n].min()
    P = [acel / C / 1e6, 2 * vel / C, 0.0]
    return xs, np.polyval(P, xs - mX) + mY


def gen_ecm(toa: np.ndarray, n_cte: int, pri_cte: float, n_par: int, pri_par: float,
            n_lin: int, n_fin: int) -> np.ndarray:
    """Superpone un RGPO a una secuencia de TOA (gen_ecm.m, tipo 0).

    Fases: retardo constante, parabólico, lineal y final constante. Devuelve los
    TOA intercalados [real, falso, real, falso...].
    """
    toa = np.asarray(toa, dtype=float).ravel()
    a = (pri_par - pri_cte) / n_par ** 2
    m = 2 * a * n_par
    b = -n_par ** 2 * a
    seq = np.concatenate([np.full(n_cte, pri_cte),
                          pri_cte + a * np.arange(n_par + 1) ** 2,
                          m * (np.arange(1, n_lin + 1) + n_par) + b + pri_cte,
                          np.full(n_fin, m * (n_lin + n_par) + b + pri_cte)])
    rep = np.resize(seq, toa.size)
    return np.column_stack([toa, toa + rep]).ravel()


# ------------------------------------------------------------ COVER PULSE
@dataclass
class CoverSequences:
    num_cover: np.ndarray      # nº de pulsos de cada secuencia de cubierta (pw > umbral)
    start_cover: np.ndarray    # índice del primer pulso de la secuencia
    num_threat: np.ndarray     # idem para pulsos amenaza (pw ≤ umbral)
    start_threat: np.ndarray


def cvp_evolucion(pw: np.ndarray, upw: float | None = None) -> CoverSequences:
    """Secuencias consecutivas de pulsos de cubierta y de amenaza (cvp_evolucion.m)."""
    pw = np.asarray(pw, dtype=float)
    if pw.size == 0:
        z = np.empty(0, dtype=int)
        return CoverSequences(z, z, z, z)
    upw = float(np.mean(pw)) if upw is None else upw
    cover = pw > upw
    change = np.concatenate(([True], cover[1:] != cover[:-1]))
    starts = np.nonzero(change)[0]
    lens = np.diff(np.concatenate((starts, [pw.size])))
    is_c = cover[starts]
    return CoverSequences(lens[is_c], starts[is_c], lens[~is_c], starts[~is_c])


def cvp_pulsos(toa: np.ndarray, pw: np.ndarray, pri: float, upw: float | None = None):
    """Comienzos y finales de pulso sincronizados con el PRI (cvp_pulsos.m).

    Devuelve (amenaza, cubierta): retardos referidos al centro medio de la amenaza.
    """
    toa = np.asarray(toa, dtype=float)
    pw = np.asarray(pw, dtype=float)
    upw = float(np.mean(pw)) if upw is None else upw
    nn, npp = pw <= upw, pw > upw
    a = np.concatenate([np.mod(toa[nn], pri), np.mod(toa[nn] + pw[nn], pri)])
    c = np.concatenate([np.mod(toa[npp], pri), np.mod(toa[npp] + pw[npp], pri)])
    off = float(np.mean(a)) if a.size else 0.0
    return a - off, c - off


def cvp_raster(toa: np.ndarray, pw: np.ndarray, pri: float, fase: float = 0.0, ref: int = 1) -> np.ndarray:
    """Ordenada del raster de cover pulse (cvp_raster.m): ref 1 comienzo, 2 mitad, 3 final del pulso."""
    toa = np.asarray(toa, dtype=float)
    pw = np.asarray(pw, dtype=float)
    off = {1: 0.0, 2: 0.5, 3: 1.0}[ref]
    return np.mod(toa + off * pw + fase, pri)
