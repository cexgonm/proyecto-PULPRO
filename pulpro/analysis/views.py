"""Visualizaciones de SITRADISER: densidad (densidad/), ordenación (ordenar/) y clustering (cluster/)."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from pulpro.analysis.dsp import hist2, margdat


def dens_toa(toa: np.ndarray, res_t: float = 0.0) -> tuple[np.ndarray, np.ndarray, float]:
    """Nº de pulsos por intervalo de tiempo (dens_toa.m). ``res_t`` en µs; 0 = automático.

    Corrección respecto al original: dens_toa.m asignaba a cada intervalo el
    número de pulsos del intervalo anterior (y perdía el primero).
    """
    toa = np.asarray(toa, dtype=float)
    if toa.size < 2:
        return np.empty(0), np.empty(0), res_t
    if res_t <= 0:
        d = np.diff(toa)
        _, _, n = margdat(d, 0, (10, 90))
        res_t = 100 * float(np.mean(d[n])) if n.size else 100 * float(np.mean(d))
    t = res_t * np.floor(toa / res_t)
    bins, counts = np.unique(t, return_counts=True)
    return bins, counts.astype(float), res_t


def ordenar(values: np.ndarray, vmin: float | None = None, vmax: float | None = None):
    """Valores ordenados dentro de [vmin, vmax] (apporden.m). Devuelve (valores, índices)."""
    v = np.asarray(values, dtype=float)
    lo = np.nanmin(v) if vmin is None else vmin
    hi = np.nanmax(v) if vmax is None else vmax
    idx = np.nonzero((v >= lo) & (v <= hi))[0]
    order = np.argsort(v[idx], kind="stable")
    return v[idx][order], idx[order]


def percentile_margins(values: np.ndarray) -> tuple[float, float]:
    """Márgenes automáticos 5-95 % (apporden: marg_automatico)."""
    mx, mn, _ = margdat(np.asarray(values, dtype=float), 0, (95, 5))
    return mn, mx


@dataclass
class ClusterResult:
    mx: float
    my: float
    dx: float
    dy: float
    h: np.ndarray            # histograma 2D filtrado (filas = Y)
    x: np.ndarray            # centros X
    y: np.ndarray            # centros Y
    idx: np.ndarray          # índices de los puntos del cluster
    n_bins: int
    f_len: int


def cluster2(X: np.ndarray, Y: np.ndarray, N: int | None = None, F: int | None = None,
             mode: str = "sitradiser") -> ClusterResult | None:
    """Clustering 2D por máximo del histograma bidimensional filtrado (cluster2.m).

    ``mode``:
      * ``"sitradiser"``: ventana ±(dx, dy) con dx = RMS de la distancia de la
        rejilla al máximo, como el original (ventana ancha).
      * ``"ponderado"``: ventana ±2σ de los puntos de la región conexa del
        histograma por encima de la mitad del máximo (más ajustada; mejora de PULPRO).
    """
    X = np.asarray(X, dtype=float)
    Y = np.asarray(Y, dtype=float)
    ok = np.isfinite(X) & np.isfinite(Y)
    if ok.sum() == 0:
        return None
    if N is None:
        N = max(min(int(np.ceil(ok.sum() / 5)), 25), 3)
    if F is None:
        F = int(np.ceil(N / 10))
    N += 1 if N % 2 == 0 else 0
    F += 1 if F % 2 == 0 else 0
    h, x, y = hist2(X[ok], Y[ok], N)
    if F > 1:
        h = ndimage.correlate(h, np.ones((F, F)) / F, mode="constant")
    r, c = np.unravel_index(int(np.argmax(h)), h.shape)
    mx, my = float(x[c]), float(y[r])
    if mode == "ponderado":
        lab, _ = ndimage.label(h >= 0.5 * h[r, c])
        region = lab == lab[r, c]
        bx = x[1] - x[0] if x.size > 1 else 1.0
        by = y[1] - y[0] if y.size > 1 else 1.0
        ix = np.clip(np.round((X - x[0]) / bx).astype(int), 0, x.size - 1)
        iy = np.clip(np.round((Y - y[0]) / by).astype(int), 0, y.size - 1)
        pts = ok & region[iy, ix]
        dx = max(2 * float(np.std(X[pts])), bx / 2) if pts.sum() > 1 else bx
        dy = max(2 * float(np.std(Y[pts])), by / 2) if pts.sum() > 1 else by
        mx, my = (float(np.mean(X[pts])), float(np.mean(Y[pts]))) if pts.any() else (mx, my)
    else:
        dx = float(np.sqrt(np.mean((mx - x) ** 2)))
        dy = float(np.sqrt(np.mean((my - y) ** 2)))
    idx = np.nonzero(ok & (X >= mx - dx) & (X <= mx + dx) & (Y >= my - dy) & (Y <= my + dy))[0]
    return ClusterResult(mx, my, dx, dy, h, x, y, idx, N, F)
