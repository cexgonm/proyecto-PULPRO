"""Análisis grupal de pulsos (carpeta grupos/ de SITRADISER).

Un *grupo* es una ráfaga de pulsos cuyo TOA, medido desde el primero, cabe en
una ventana ``v``. Sirve para PRI agrupadas (PPG/PGRI), códigos de pulsos y
para detectar contramedidas tipo RGPO (pulso real + falsos retrasados).
Los índices son de 0 a n-1 sobre el vector de TOA recibido.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Groups:
    start: np.ndarray        # índice del primer pulso de cada grupo
    count: np.ndarray        # nº de pulsos de cada grupo

    def __len__(self) -> int:
        return int(self.start.size)

    def pulses(self) -> np.ndarray:
        """Índices de todos los pulsos que forman grupos (grp_pulsos.m)."""
        return grp_pulsos(self.start, self.count)


def grp_det(toa: np.ndarray, v: float) -> Groups:
    """Detección de grupos con ventana ``v`` µs acumulada desde el primer pulso (grp_det.m)."""
    toa = np.asarray(toa, dtype=float)
    d = np.diff(toa)
    starts, counts = [], []
    i, L = 0, d.size
    while i < L:
        s = d[i]
        if s <= v:
            k = 1
            starts.append(i)
            while s <= v:
                k += 1
                i += 1
                if i >= L:
                    break
                s += d[i]
            counts.append(k)
        i += 1
    return Groups(np.asarray(starts, dtype=np.int64), np.asarray(counts, dtype=np.int64))


def grp_pulsos(start: np.ndarray, count: np.ndarray) -> np.ndarray:
    if len(start) == 0:
        return np.empty(0, dtype=np.int64)
    return np.concatenate([np.arange(s, s + c) for s, c in zip(start, count)]).astype(np.int64)


def grp_toa(toa: np.ndarray, g: Groups) -> np.ndarray:
    """TOA de cada pulso de grupo referido al primero del grupo (grp_toa.m / grp_hist.m)."""
    toa = np.asarray(toa, dtype=float)
    if len(g) == 0:
        return np.empty(0)
    return np.concatenate([toa[s:s + c] - toa[s] for s, c in zip(g.start, g.count)])


def grp_cod(toa: np.ndarray, g: Groups) -> tuple[np.ndarray, np.ndarray]:
    """Duplas [TOA del grupo, retardo dentro del grupo] por pulso (grp_cod.m).

    También devuelve la matriz de codificación (grupos × posición, NaN de relleno).
    """
    toa = np.asarray(toa, dtype=float)
    if len(g) == 0:
        return np.empty((0, 2)), np.empty((0, 0))
    cod = np.column_stack([np.repeat(toa[g.start], g.count), grp_toa(toa, g)])
    L = int(g.count.max())
    mat = np.full((len(g), L), np.nan)
    for r, (s, c) in enumerate(zip(g.start, g.count)):
        mat[r, :c] = toa[s:s + c] - toa[s]
    return cod, mat


def grp_sup(g: Groups, n_total: int, modo: int = 0) -> np.ndarray:
    """Índices a suprimir (grp_sup.m): modo 0 = grupos completos, 1 = todos menos el primero."""
    if len(g) == 0:
        return np.empty(0, dtype=np.int64)
    if modo == 0:
        return g.pulses()
    parts = [np.arange(s + 1, s + c) for s, c in zip(g.start, g.count)]
    return np.concatenate(parts).astype(np.int64) if parts else np.empty(0, dtype=np.int64)
