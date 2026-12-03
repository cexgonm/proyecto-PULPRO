"""Utilidades DSP de SITRADISER (carpeta tools_dsp) con la semántica de MATLAB.

Convenciones: ``std`` muestral (ddof=1) y percentiles «hazen» como ``prctile``.
"""
from __future__ import annotations

import numpy as np


def _std(d: np.ndarray) -> float:
    d = np.asarray(d, dtype=float)
    return float(np.std(d, ddof=1)) if d.size > 1 else 0.0


def mhist(d: np.ndarray, bins) -> tuple[np.ndarray, np.ndarray]:
    """``[h, x] = hist(d, N)`` o ``hist(d, centros)`` de MATLAB."""
    d = np.asarray(d, dtype=float).ravel()
    if np.isscalar(bins) or np.ndim(bins) == 0:
        n = int(bins)
        lo, hi = (float(d.min()), float(d.max())) if d.size else (0.0, 1.0)
        if lo == hi:
            lo, hi = lo - 0.5, hi + 0.5
        edges = np.linspace(lo, hi, n + 1)
        x = (edges[:-1] + edges[1:]) / 2
        h, _ = np.histogram(d, bins=edges)
        return h.astype(float), x
    x = np.asarray(bins, dtype=float).ravel()
    if x.size == 1:
        return np.array([float(d.size)]), x
    mid = (x[:-1] + x[1:]) / 2
    edges = np.concatenate(([-np.inf], mid, [np.inf]))
    h, _ = np.histogram(d, bins=edges)
    return h.astype(float), x


def margdat(d: np.ndarray, tmarg: int = 0, pmarg=(97, 3)):
    """Márgenes de un vector (margdat.m). Devuelve (máx, mín, índices dentro)."""
    d = np.asarray(d, dtype=float).ravel()
    if d.size == 0:
        return None, None, np.empty(0, dtype=int)
    if tmarg > 0:
        sd = np.sort(d)
        n = np.nonzero((sd >= min(pmarg)) & (sd <= max(pmarg)))[0]
        if n.size:
            mx, mn = float(sd[n[-1]]), float(sd[n[0]])
        else:
            mx, mn = float(max(pmarg)), float(min(pmarg))
    elif tmarg == 0:
        L = d.size
        sd = np.sort(d)
        sv = np.sqrt(_std(d))
        mx = float(sd[min(int(np.ceil(L * max(pmarg) / 100)), L) - 1])
        mn = float(sd[max(int(np.floor(L * min(pmarg) / 100)), 1) - 1])
        md = float(sd[max(int(round(L / 2)), 1) - 1])
        mx = max(mx, min(md + sv, float(d.max())))
        mn = min(mn, max(md - sv, float(d.min())))
    else:
        mx, mn = float(d.max()), float(d.min())
    n = np.nonzero((mn <= d) & (d <= mx))[0]
    return mx, mn, n


def filtmax(x: np.ndarray, N: int, tb: int = 1) -> np.ndarray:
    """Detector de máximos locales en ventana N (filtmax.m, modo tb=1 con mesetas)."""
    x = np.asarray(x, dtype=float).ravel()
    L = x.size
    N = 3 if N < 3 else (N + 1 if N % 2 == 0 else N)
    y = np.zeros(L)
    if L == 0:
        return y
    if L <= N:
        y[int(np.argmax(x))] = 1
        return y
    m, M = N // 2, (N + 1) // 2
    if tb == 0:
        if x[0] > x[1]:
            y[1] = 1          # (sic) el original marca y(2)
        for i in range(1, m):
            if x[i] == x[:2 * i + 1].max() and x[i] > x[i + 1] and x[i] > x[i - 1]:
                y[i] = 1
        for i in range(M - 1, L - M):
            if x[i] == x[i - m:i + m + 1].max() and x[i] > x[i + 1] and x[i] > x[i - 1]:
                y[i] = 1
        for i in range(L - m - 1, L - 1):
            if x[i] == x[i - (L - 1 - i):].max() and x[i] > x[i + 1] and x[i] > x[i - 1]:
                y[i] = 1
        if x[-1] > x[-2]:
            y[-1] = 1
        return y
    ix = -1

    def check(i, win_max):
        nonlocal ix
        if x[i] != win_max:
            return
        if x[i] > x[i - 1] and x[i] > x[i + 1]:
            y[i] = 1
            ix = -1
        elif x[i] > x[i - 1] and x[i] == x[i + 1]:
            ix = i
        elif x[i] == x[i - 1] and x[i] > x[i + 1]:
            if ix >= 0:
                y[int(round((i + ix) / 2))] = 1

    if x[0] == x[:m].max() and x[0] > x[1]:
        y[0] = 1
    for i in range(1, m):
        check(i, x[:i + m + 1].max())
    for i in range(M - 1, L - M):
        check(i, x[i - m:i + m + 1].max())
    for i in range(L - m - 1, L - 1):
        check(i, x[i - m:].max())
    if x[-1] == x[-m - 1:].max() and x[-1] > x[-2]:
        y[-1] = 1
    return y


def hist_max(d: np.ndarray, N: int, L: int = 5, m=None, norm: bool = True):
    """Picos de un histograma con su porcentaje y estadísticos (hist_max.m).

    Devuelve (Hmx, Xmx, p, h, x, e) con e = [mín, máx, p25, p95, std, moda] por pico.
    """
    d = np.asarray(d, dtype=float).ravel()
    if d.size == 0:
        z = np.empty(0)
        return z, z, z, z, z, np.empty((0, 6))
    Md, md = float(d.max()), float(d.min())
    N = max(int(N), 1)
    if Md == md:
        if N == 1:
            r = 0.2 if md == 0 else 0.2 * abs(md)
            h, x = np.array([float(d.size)]), np.array([md])
        else:
            r = 0.2 * abs(md) / (N - 1) if md != 0 else 0.2 / (N - 1)
            h, x = mhist(d, np.arange(md - r, Md + r + r / 2, r))
    else:
        if N == 1:
            r = Md - md
            h, x = np.array([float(d.size)]), np.array([(Md + md) / 2])
        else:
            r = (Md - md) / (N - 1)
            h, x = mhist(d, N)
    if norm and h.sum() > 0:
        h = h / h.sum()
    if L % 2 == 0:
        L += 1
    nb = h.size
    pp = np.nonzero(filtmax(h, L, 1) > 0)[0]
    Xmx, Hmx, p = np.zeros(pp.size), np.zeros(pp.size), np.zeros(pp.size)
    e = np.zeros((pp.size, 6))
    for k, pk in enumerate(pp):
        sel = d[((x[pk] - r) < d) & (d < (x[pk] + r))]
        Xmx[k] = np.median(sel) if sel.size else x[pk]
        Hmx[k] = h[pk]
        mh = max(int(np.floor(pk - L / 2)), 0)
        Mh = min(int(np.ceil(pk + L / 2)), nb - 1)
        if k > 0 and min(int(np.ceil(pp[k - 1] + L / 2)), nb - 1) >= mh:
            mh = max(int(np.ceil((pk + pp[k - 1]) / 2)), 0)
        if k < pp.size - 1 and Mh >= max(int(np.floor(pp[k + 1] - L / 2)), 0):
            Mh = min(int(np.floor((pk + pp[k + 1]) / 2)), nb - 1)
        p[k] = h[mh:Mh + 1].sum()
        dd = d[(d >= x[mh]) & (d <= x[Mh])]
        if dd.size:
            prc = np.percentile(dd, [0, 25, 95, 100], method="hazen")
            vals, cnt = np.unique(dd, return_counts=True)
            e[k] = [prc[0], prc[3], prc[1], prc[2], _std(dd), vals[np.argmax(cnt)]]
    p = p / max(p.sum(), h.sum()) * 100 if p.size else p
    if Xmx.size >= 2:
        keep = np.ones(Xmx.size, bool)
        keep[:-1] = np.diff(Xmx) != 0
        Xmx, Hmx, p, e = Xmx[keep], Hmx[keep], p[keep], e[keep]
    if m is None:
        m = p.max() * 0.1 if p.size else 0
    keep = p >= m
    return Hmx[keep], Xmx[keep], p[keep], h, x, e[keep]


def filtmed(x: np.ndarray, N: int) -> np.ndarray:
    """Mediana móvil con bordes de ventana reducida (filtmed.m)."""
    x = np.asarray(x, dtype=float).ravel()
    L = x.size
    if N == 1 or L < N:
        return x.copy()
    from numpy.lib.stride_tricks import sliding_window_view
    m = N // 2
    y = np.empty(L)
    y[m:L - m] = np.median(sliding_window_view(x, 2 * m + 1), axis=1)
    for i in list(range(m)) + list(range(L - m, L)):
        h = min(m, i, L - 1 - i)
        y[i] = np.median(x[i - h:i + h + 1])
    return y


def dft(t: np.ndarray, x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """DFT de muestras no uniformes (dft.m), por bloques para no agotar memoria."""
    t = np.asarray(t, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    f = np.asarray(f, dtype=float).ravel()
    out = np.empty(f.size, dtype=complex)
    step = max(1, 2_000_000 // max(t.size, 1))
    for a in range(0, f.size, step):
        fb = f[a:a + step]
        out[a:a + step] = np.exp(-2j * np.pi * np.outer(fb, t)) @ x
    return out


def hist2(X: np.ndarray, Y: np.ndarray, N: int = 10, M: int | None = None):
    """Histograma bidimensional (hist2.m). Devuelve (h[M×N], x centros, y centros)."""
    X = np.asarray(X, dtype=float).ravel()
    Y = np.asarray(Y, dtype=float).ravel()
    M = N if M is None else M
    if N == 1:
        return np.array([[X.size + Y.size]], float), np.array([X.mean()]), np.array([Y.mean()])
    mxx, mnx = X.max(), X.min()
    if mxx == mnx:
        mxx, mnx = mxx * 1.1, mnx * 0.9
        if mxx == mnx:
            mxx, mnx = mxx + 0.5, mnx - 0.5
    mxy, mny = Y.max(), Y.min()
    if mxy == mny:
        mxy, mny = mxy * 1.1, mny * 0.9
        if mxy == mny:
            mxy, mny = mxy + 0.5, mny - 0.5
    bx, by = (mxx - mnx) / (N - 1), (mxy - mny) / (M - 1)
    ix = np.floor((X - mnx + bx / 2) / bx).astype(int)
    iy = np.floor((Y - mny + by / 2) / by).astype(int)
    ok = (ix >= 0) & (ix < N) & (iy >= 0) & (iy < M)
    h = np.zeros((M, N))
    np.add.at(h, (iy[ok], ix[ok]), 1)
    # Corrección respecto al original: hist2.m etiqueta el bin k como mnx + k·bx + bx/2,
    # pero lo llena con los datos centrados en mnx + k·bx (desfase de medio bin).
    x = mnx + np.arange(N) * bx
    y = mny + np.arange(M) * by
    return h, x, y
