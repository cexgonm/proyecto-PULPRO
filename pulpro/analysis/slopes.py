"""Forma de pulso y pendientes de subida/bajada (carpeta pendientes/ de SITRADISER: appendnt, tsb_*.m).

Para cada pulso se lee el segmento AM de la captura, se centra el pulso y se
miden los tiempos entre el ``PorcTb`` % y el ``PorcTs`` % de su amplitud
máxima en el flanco de subida y en el de bajada. La «pendiente» de
SITRADISER es ese tiempo dividido por el salto de amplitud (µs/V).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pulpro.analysis.results import res_pw


@dataclass
class PulseShapes:
    pulses: np.ndarray            # (n_pulsos × Lpulso) amplitudes centradas, NaN fuera del segmento
    t: np.ndarray                 # µs respecto al centro
    pts: np.ndarray               # pendiente de subida (µs/V)
    ptb: np.ndarray               # pendiente de bajada (µs/V)
    ts: np.ndarray                # tiempo de subida (µs)
    tb: np.ndarray                # tiempo de bajada (µs)
    marks: dict = field(default_factory=dict)   # gálibos (µs, V)
    Fm: float = 0.0
    ok: np.ndarray = None         # pulsos medidos


def tsb_pulsos(sig, toa: np.ndarray, pw: np.ndarray, mx_pw: float = 1.0, porc_ts: float = 80,
               porc_tb: float = 20) -> PulseShapes:
    """Extrae los pulsos y mide subida/bajada (tsb_pulsos.m).

    Correcciones respecto al original:
    * el tiempo de bajada ``tb`` era la pendiente (se dividía también por la amplitud);
    * los recorridos por los flancos no comprueban los límites del segmento y
      podían salirse del vector; aquí se detienen en el borde.
    """
    toa = np.asarray(toa, dtype=float)
    pw = np.asarray(pw, dtype=float)
    Fm = sig.Fm
    n = toa.size
    Lp = int(np.ceil((pw.max() + mx_pw) * Fm)) if n else 0
    Lp += Lp % 2
    pulses = np.full((n, Lp), np.nan)
    pts, ptb, ts, tb = (np.full(n, np.nan) for _ in range(4))
    ok = np.zeros(n, bool)
    mk = dict(mx_mi=-np.inf, mn_mi=np.inf, mn_pa=np.inf, mx_pa=-np.inf, MX_pa=-np.inf,
              mx_mf=-np.inf, mn_mf=np.inf)
    te_all = sig.te()
    for i in range(n):
        k = sig.segment_of(toa[i])
        seg = sig.read("AM", k)
        L = seg.size
        te = te_all[k - 1]
        nmp = int(np.ceil((pw[i] + mx_pw) * Fm))
        nmp -= nmp % 2
        pcp = (toa[i] - te + pw[i] / 2) * Fm
        npi = np.round(np.arange(1, nmp + 1) - nmp / 2 + pcp).astype(int)
        npi = npi[(npi >= 1) & (npi <= L)]
        col = npi + int(np.ceil(Lp / 2 - pcp)) - 1
        good = (col >= 0) & (col < Lp)
        pulses[i, col[good]] = seg[npi[good] - 1]
        mi = int(round((toa[i] - te) * Fm))
        mf = int(round(mi + pw[i] * Fm))
        if mi < 1 or mf > L or mf <= mi:
            continue
        mx_pa = float(seg[mi - 1:mf].max())
        a_ts, a_tb = porc_ts * mx_pa / 100, porc_tb * mx_pa / 100
        if a_ts <= a_tb:
            continue
        na = 0
        while mi + na <= L and seg[mi + na - 1] <= a_ts:
            na += 1
        nd = 0
        while mi - nd >= 1 and seg[mi - nd - 1] >= a_tb:
            nd += 1
            if mi - nd < 2:
                break
        ts[i] = (na + nd) / Fm
        pts[i] = ts[i] / (a_ts - a_tb)
        mk["mx_mi"] = max(mk["mx_mi"], Lp / 2 - pcp + (mi + na))
        mk["mn_mi"] = min(mk["mn_mi"], Lp / 2 - pcp + (mi - nd))
        na = 0
        while mf - na >= 1 and seg[mf - na - 1] <= a_ts:
            na += 1
        nd = 0
        while mf + nd <= L and seg[mf + nd - 1] >= a_tb:
            nd += 1
            if mf + nd > L - 1:
                break
        tb[i] = (na + nd) / Fm
        ptb[i] = tb[i] / (a_ts - a_tb)
        mk["mx_mf"] = max(mk["mx_mf"], Lp / 2 - pcp + (mf + nd))
        mk["mn_mf"] = min(mk["mn_mf"], Lp / 2 - pcp + (mf - na))
        mk["mn_pa"] = min(mk["mn_pa"], a_ts)
        mk["mx_pa"] = max(mk["mx_pa"], a_tb)
        mk["MX_pa"] = max(mk["MX_pa"], mx_pa)
        ok[i] = True
    for key in ("mx_mi", "mn_mi", "mx_mf", "mn_mf"):
        mk[key] = (mk[key] - Lp / 2) / Fm if np.isfinite(mk[key]) else np.nan
    t = (np.arange(Lp) - Lp / 2) / Fm
    return PulseShapes(pulses, t, pts, ptb, ts, tb, mk, Fm, ok)


def tsb_pendientes(pts: np.ndarray, ptb: np.ndarray, pmax: float = 90, pmin: float = 10):
    """Percentiles 90-50-10 de las pendientes (tsb_pendientes.m)."""
    def pr(v):
        v = v[np.isfinite(v)]
        if v.size == 0:
            return (np.nan, np.nan, np.nan)
        return tuple(np.percentile(v, [pmax, 50, pmin], method="hazen"))
    return pr(np.asarray(pts)), pr(np.asarray(ptb))


def tsb_result(sh: PulseShapes, pw: np.ndarray) -> dict:
    """Resultados por nivel de PW y totales (tsb_result.m)."""
    pw = np.asarray(pw, dtype=float)
    r = res_pw(pw)
    out = {"niveles": [], "texto": ""}
    if not r.dat.ok:
        out["texto"] = "No se han podido determinar los niveles de PW"
        return out
    res = 0.1
    lines = ["RESULTADOS PARCIALES"]
    for val, perc in r.levels():
        n = (pw <= val + 2 * res) & (pw >= val - 2 * res) & sh.ok
        (s90, s50, s10), (b90, b50, b10) = tsb_pendientes(sh.pts[n], sh.ptb[n])
        lv = dict(pw=val, porc=perc, pts=(s90, s50, s10), ptb=(b90, b50, b10),
                  ts=(np.nanmax(sh.ts[n]) if n.any() else np.nan, np.nanmean(sh.ts[n]) if n.any() else np.nan,
                      np.nanmin(sh.ts[n]) if n.any() else np.nan),
                  tb=(np.nanmax(sh.tb[n]) if n.any() else np.nan, np.nanmean(sh.tb[n]) if n.any() else np.nan,
                      np.nanmin(sh.tb[n]) if n.any() else np.nan))
        out["niveles"].append(lv)
        lines += [f"   PW (µs) = {val:.2f}   ({perc:.0f} %)",
                  f"      pts (µs/V) = {s90:8.3f}  {s50:8.3f}  {s10:8.3f}",
                  f"      ptb (µs/V) = {b90:8.3f}  {b50:8.3f}  {b10:8.3f}"]
    lv = out["niveles"]

    def agg(key, j, fn):
        vals = [x[key][j] for x in lv if np.isfinite(x[key][j])]
        return float(fn(vals)) if vals else np.nan

    tot = {}
    for key in ("pts", "ptb", "ts", "tb"):
        tot[key] = (agg(key, 0, np.max), agg(key, 1, np.mean), agg(key, 2, np.min))
    out["totales"] = tot
    lines += ["", "RESULTADOS TOTALES", "", "Tiempos          :     Máx        Med        Mín",
              "   ts (µs)      = " + "  ".join(f"{v:9.3f}" for v in tot["ts"]),
              "   tb (µs)      = " + "  ".join(f"{v:9.3f}" for v in tot["tb"]),
              "", "Pendientes       :     Máx        Med        Mín",
              "   pts (µs/V)   = " + "  ".join(f"{v:9.3f}" for v in tot["pts"]),
              "   ptb (µs/V)   = " + "  ".join(f"{v:9.3f}" for v in tot["ptb"])]
    out["texto"] = "\n".join(lines)
    return out
