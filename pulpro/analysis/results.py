"""Análisis automático e interpulso (carpeta result/ de SITRADISER).

* ``res_dat``: clasifica la distribución de un descriptor (constante, jitter,
  uniforme/random, gaussiana o multivaluada) a partir de los picos de su histograma.
* ``res_pri``, ``res_pw``, ``res_pf``: resultados de PRI (con grupos PPG/PGRI y tipo
  de variación: constante, jitter, random, stagger, switch), PW y PF.
* ``res_auto``: análisis automático (appresul/res_auto.m).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pulpro.analysis.dsp import _std, hist_max, margdat
from pulpro.analysis.groups import grp_det, grp_sup, grp_toa

DIST_NAMES = {0: "CONSTANTE", 1: "JITTER", 2: "UNIFORME", 3: "GAUSSIANA", 4: "MULTIVALUADA"}


@dataclass
class DatResult:
    """Salida de res_dat: niveles (valor, %), estadísticos [mín, medio, máx], tipo de distribución."""
    levels: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))   # filas [valor, %]
    stats: np.ndarray = field(default_factory=lambda: np.empty((0, 6)))    # [mín, máx, p25, p95, std, moda]
    est: tuple[float, float, float] | None = None
    dist: int | None = None
    h: np.ndarray = field(default_factory=lambda: np.empty(0))
    x: np.ndarray = field(default_factory=lambda: np.empty(0))
    robust_from: int | None = None      # tipo original si la clasificación robusta lo cambió

    @property
    def ok(self) -> bool:
        return self.est is not None and self.dist is not None


def robust_dist(d: np.ndarray, out: "DatResult") -> int | None:
    """Mejora de PULPRO: reclasifica una distribución «multivaluada» con muchos niveles.

    Si los datos son compatibles con una uniforme (Kolmogorov-Smirnov, p > 0,05)
    se toma como UNIFORME (2). Unos pocos niveles discretos (stagger, switch)
    no pasan el test y se quedan como están. Devuelve None si no cambia nada.
    """
    from scipy import stats
    if out.dist != 4 or len(out.levels) < 3 or d.size < 20:
        return None
    lo, hi = float(d.min()), float(d.max())
    if hi > lo and stats.kstest(d, "uniform", args=(lo, hi - lo)).pvalue > 0.05:
        return 2
    return None


def res_dat(d: np.ndarray, r: float = 1.0, pesp=None, perc=(3, 97), lim=None, K: float = 0.01,
            robust: bool = False) -> DatResult:
    """Niveles y tipo de distribución de un descriptor (res_dat.m).

    ``robust`` activa la reclasificación de ``robust_dist`` (no está en el original).
    """
    out = DatResult()
    d = np.asarray(d, dtype=float).ravel()
    d = d[np.isfinite(d)]
    if d.size == 0:
        return out
    max_d = min_d = None
    if perc:
        max_d, min_d, n = margdat(d, 0, (max(perc), min(perc)))
        if n.size == 0:
            return out
        d = d[n]
    if lim:
        max_d, min_d, n = margdat(d, 1, (max(lim), min(lim)))
        if n.size == 0:
            return out
        d = d[n]
    if max_d is None:
        max_d, min_d = float(d.max()), float(d.min())
    s = np.sqrt((d.max() - d.min()) ** 2 / 12)
    N = max(int(np.ceil((max_d - min_d + r) / r)), 1)
    L = 1 if N == 1 else (N - 1 if N < 5 else 5)
    Hmx, Xmx, porc, h, x, e = hist_max(d, N, L, pesp)
    out.h, out.x = h, x
    nn = Xmx.size
    if nn == 0:
        return out
    sd = _std(d)
    if sd == 0:
        m = float(d.mean())
        out.dist, out.est = 0, (m, m, m)
        out.levels = np.array([[m, 100.0]])
        out.stats = e[:1] if e.size else np.zeros((1, 6))
    elif nn == 1:
        k = abs(Xmx[0] * 0.05)
        dd = d[(d <= Xmx[0] + k) & (d >= Xmx[0] - k)]
        if dd.size == 0:
            dd = np.array([Xmx[0]])
        mx, mn, n = margdat(dd, 0, (5, 95))
        merr = max(abs(mx - Xmx[0]), abs(mn - Xmx[0])) * 100 / abs(Xmx[0]) if Xmx[0] else 0.0
        out.dist = 0 if merr < 0.5 else (1 if merr < 2 else 3)
        m = float(dd[n].mean())
        out.levels = np.array([[m, n.size / d.size * 100]])
        out.stats = e
        out.est = (mn, m, mx)
    elif abs(1 - s / sd) < K:
        out.dist = 2
        mx, mn, _ = margdat(d, 0, (2, 98))
        out.levels = np.column_stack([Xmx, porc])
        out.stats = e
        out.est = (mn, float(d.mean()), mx)
    else:
        out.dist = 4
        k = abs((Xmx[-1] - Xmx[0]) / nn * 0.1)
        sel = d[(d < Xmx[0] + k) & (d > Xmx[0] - k)]
        mn = float(d.min()) if sel.size == 0 else min(margdat(sel, 0, (5, 95))[1], Xmx[0])
        sel = d[(d < Xmx[-1] + k) & (d > Xmx[-1] - k)]
        mx = float(d.max()) if sel.size == 0 else max(margdat(sel, 0, (5, 95))[0], Xmx[-1])
        out.levels = np.column_stack([Xmx, porc])
        out.stats = e
        out.est = (mn, (mx + mn) / 2, mx)
        if robust:
            nd = robust_dist(d, out)
            if nd is not None:
                out.robust_from = out.dist
                out.dist = nd
                mx2, mn2, _ = margdat(d, 0, (2, 98))
                out.est = (mn2, float(d.mean()), mx2)
    return out


# ------------------------------------------------------------------------- PRI
@dataclass
class GroupPri:
    ppg: DatResult | None = None       # pulsos por grupo
    pgri: DatResult | None = None      # retardos dentro del grupo
    window: float = 0.0
    toa_clean: np.ndarray | None = None
    keep: np.ndarray | None = None     # índices (sobre el TOA de entrada) que quedan


def grp_pri(toa: np.ndarray, v: float = -40, r: float = 1, pdet: float = 50, pesp: float = 10) -> GroupPri:
    """PRI agrupada: detecta grupos y deja solo su primer pulso (grp_pri.m).

    ``v < 0`` = automático: ventana = min(0,25·media(DTOA), |v|).
    """
    toa = np.asarray(toa, dtype=float)
    out = GroupPri(toa_clean=toa, keep=np.arange(toa.size))
    if toa.size < 2:
        return out
    if v < 0:
        v = min(0.25 * float(np.mean(np.diff(toa))), abs(v))
    out.window = v
    g = grp_det(toa, v)
    if len(g) == 0 or g.count.sum() / toa.size < 0.01 * pdet:
        return out
    ppg = res_dat(g.count.astype(float), 1, pesp)
    if not ppg.ok:
        return out
    ppg.levels[:, 0] = np.round(ppg.levels[:, 0])
    t0 = grp_toa(toa, g)
    t0 = t0[t0 != 0]
    pgri = res_dat(t0, r, pesp)
    if not pgri.ok:
        return out
    sup = grp_sup(g, toa.size, 1)
    keep = np.setdiff1d(np.arange(toa.size), sup)
    out.ppg, out.pgri, out.toa_clean, out.keep = ppg, pgri, toa[keep], keep
    return out


def tipo_pri(toa: np.ndarray, dist: int | None, levels: np.ndarray | None) -> str:
    """Tipo de variación de PRI (tipo_pri.m)."""
    if dist is None or dist < 0:
        return "DESCONOCIDA"
    if dist == 0:
        return "CONSTANTE"
    if dist in (1, 3):
        return "JITTER"
    if dist == 2:
        return "RANDOM"
    N = 0 if levels is None else len(levels)
    toa = np.asarray(toa, dtype=float)
    if N == 0 or toa.size <= 2 * N:
        return "SWITCH"
    frame = toa[N:] - toa[:-N]
    if abs(1 - np.median(frame) / float(np.sum(levels))) > 0.01:
        return "SWITCH"
    # Corrección respecto al original: además de que la trama dure la suma de
    # los niveles, se exige que la secuencia se repita: en un stagger la DTOA
    # cambia mucho de un pulso al siguiente pero casi nada a N pulsos
    # (DTOA[k] ≈ DTOA[k+N]). En un jitter ambas diferencias son parecidas.
    d = np.diff(toa)
    e_n = float(np.median(np.abs(d[N:] - d[:-N])))
    e_1 = float(np.median(np.abs(d[1:] - d[:-1])))
    return "STAGGER" if e_1 > 0 and e_n < 0.25 * e_1 else "SWITCH"


def pvpri(toa: np.ndarray, res: float = 0.05, lim: float = 100.0, pesp: float = 10.0):
    """Periodo de variación de la PRI (pvpri.m): DFT de la DTOA normalizada en 0…lim Hz.

    Corrección respecto al original: la condición de detección de pvpri.m comparaba el máximo
    normalizado con lim/100 (= 1), que nunca se cumple; aquí se usa el umbral pesp % previsto.
    Devuelve (frecuencia Hz | None, f, |X|/N).
    """
    toa = np.asarray(toa, dtype=float)
    if toa.size <= 10:
        return None, np.empty(0), np.empty(0)
    from pulpro.analysis.dsp import dft
    d = np.concatenate(([toa[1] - toa[0]], np.diff(toa)))
    d = d - d.mean()
    if np.max(np.abs(d)) == 0:
        return None, np.empty(0), np.empty(0)
    d = d / np.max(np.abs(d))
    f = np.arange(res, lim + res / 2, res)                 # sin la componente continua
    X = np.abs(dft(toa / 1e6, d, f)) / toa.size
    k = int(np.argmax(X))
    return (float(f[k]) if X[k] > pesp / 100 else None), f, X


PRI_DEFAULTS = dict(vppg=-40.0, detg=50.0, detMm=1, Mx=10000.0, mn=10.0, esp=5.0, res=1.0, robust=False)
PW_DEFAULTS = dict(detMm=1, Mx=100.0, mn=0.1, esp=5.0, res=0.1, robust=False)
PF_DEFAULTS = dict(detMm=1, Mx=None, mn=None, esp=5.0, res=1.0, robust=False)


@dataclass
class ParamResult:
    """Resultado de PRI, PW o PF con los mismos campos que str_res de SITRADISER."""
    name: str
    dat: DatResult
    tipo: str = ""
    maximo: float | None = None
    medio: float | None = None
    minimo: float | None = None
    extra: dict = field(default_factory=dict)

    def levels(self) -> list[tuple[float, float]]:
        return [(float(a), float(b)) for a, b in self.dat.levels] if self.dat.ok else []


def res_pri(toa: np.ndarray, p: dict | None = None) -> ParamResult:
    """Resultados de PRI (res_pri.m)."""
    p = {**PRI_DEFAULTS, **(p or {})}
    toa = np.asarray(toa, dtype=float)
    gp = grp_pri(toa, p["vppg"], p["res"], p["detg"])
    extra = {"ventana_grupos": gp.window}
    if gp.ppg is not None:
        extra["PPGs"] = gp.ppg.levels
        extra["PGRIs"] = gp.pgri.levels
        extra["PPG"] = float(gp.ppg.levels[np.argmax(gp.ppg.levels[:, 1]), 0])
        extra["PGRI"] = float(gp.pgri.levels[np.argmax(gp.pgri.levels[:, 1]), 0])
    t = gp.toa_clean
    if p["detMm"] == 1:
        dat = res_dat(np.diff(t), p["res"], p["esp"], (2, 98), (p["Mx"], p["mn"]), 0.01, p["robust"])
    else:
        dat = res_dat(np.diff(t), p["res"], p["esp"], (0, 100), (p["Mx"], p["mn"]), 0.0, p["robust"])
    out = ParamResult("PRI", dat, extra=extra)
    if not dat.ok:
        out.tipo = "DESCONOCIDA"
        return out
    out.minimo, _, out.maximo = dat.est
    out.medio = float(np.mean(dat.levels[:, 0]))
    out.tipo = tipo_pri(t, dat.dist, dat.levels[:, 0])
    if p["robust"] and dat.dist == 2 and (dat.est[2] - dat.est[0]) / max(dat.est[1], 1e-12) < 0.2:
        out.tipo = "JITTER"        # PULPRO: uniforme estrecha (< ±10 %) = jitter; SITRADISER la llama RANDOM
    out.extra["PRFs"] = np.column_stack([1e6 / dat.levels[:, 0], dat.levels[:, 1]])
    out.extra["MPRF"] = 1e6 / dat.est[0] if dat.est[0] else None
    out.extra["mPRF"] = 1e6 / dat.est[2] if dat.est[2] else None
    out.extra["mdPRF"] = float(np.mean(1e6 / dat.levels[:, 0]))
    if out.tipo not in ("CONSTANTE",):
        fv, f, X = pvpri(t)
        out.extra["PVPRI_hz"] = fv
        out.extra["_pvpri_curve"] = (f, X)
    return out


def _res_param(name: str, v: np.ndarray, p: dict, perc, K: float, tipos: dict) -> ParamResult:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if v.size == 0:
        return ParamResult(name, DatResult(), "")
    Mx = p["Mx"] if p.get("Mx") is not None else float(v.max())
    mn = p["mn"] if p.get("mn") is not None else float(v.min())
    if p["detMm"] == 1:
        dat = res_dat(v, p["res"], p["esp"], perc, (Mx, mn), K, p.get("robust", False))
    else:
        dat = res_dat(v, p["res"], p["esp"], (0, 100), (Mx, mn), 0.0, p.get("robust", False))
    out = ParamResult(name, dat)
    if dat.ok:
        out.minimo, _, out.maximo = dat.est
        out.medio = float(np.mean(dat.levels[:, 0]))
        out.tipo = tipos.get(dat.dist, "SWITCH")
    return out


def res_pw(pw: np.ndarray, p: dict | None = None) -> ParamResult:
    """Resultados de PW (res_pw.m): constante, random o switch."""
    return _res_param("PW", pw, {**PW_DEFAULTS, **(p or {})}, (3, 97), 0.01,
                      {0: "CONSTANTE", 1: "CONSTANTE", 3: "CONSTANTE", 2: "RANDOM"})


def res_pf(pf: np.ndarray, p: dict | None = None) -> ParamResult:
    """Resultados de PF (res_pf.m): constante, jitter, random (ágil) o switch."""
    return _res_param("PF", pf, {**PF_DEFAULTS, **(p or {})}, (3, 97), 0.005,
                      {0: "CONSTANTE", 1: "JITTER", 3: "JITTER", 2: "RANDOM"})


def res_auto(toa, pw=None, pf=None, robust: bool = False) -> dict[str, ParamResult]:
    """Análisis automático (res_auto.m): sin espúreos ni percentiles, niveles ordenados por %."""
    out = {"PRI": res_pri(toa, dict(esp=0, detMm=0, mn=1, robust=robust))}
    if pw is not None:
        out["PW"] = res_pw(pw, dict(esp=0, detMm=0, robust=robust))
    if pf is not None:
        out["PF"] = res_pf(pf, dict(esp=0, detMm=0, robust=robust))
    for r in out.values():
        if r.dat.ok and r.dat.levels.size:
            r.dat.levels = r.dat.levels[np.argsort(-r.dat.levels[:, 1], kind="stable")]
    return out
