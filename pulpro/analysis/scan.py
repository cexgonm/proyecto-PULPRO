"""Análisis de exploración (scan) de antena (carpeta scan/ y result/res_scn.m de SITRADISER).

1. ``scn_haz``: separa los paso de haz (ráfagas de pulsos con DTOA ≤ ventana).
2. ``scn_par``: por cada haz, TOA y amplitud del máximo y ancho a −3 dB.
3. ``scn_tipo``: periodo de scan con el histograma de las diferencias de TOA
   entre máximos (1 pico = circular, 2 = sectorial) y la DFT de esos TOA.
4. ``res_scn``: tipo, periodo, velocidad y ancho de haz en grados.
Tiempos de entrada en µs; las salidas de scan están en segundos, como en el original.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pulpro.analysis.dsp import dft, filtmax, filtmed, hist_max, margdat
from pulpro.analysis.results import res_dat


@dataclass
class Beams:
    start: np.ndarray
    count: np.ndarray
    window: float               # ventana de haz (µs)

    def __len__(self):
        return int(self.start.size)

    def pulses(self, which: np.ndarray | None = None) -> np.ndarray:
        sel = np.arange(len(self)) if which is None else np.asarray(which, dtype=int)
        if sel.size == 0:
            return np.empty(0, dtype=np.int64)
        return np.concatenate([np.arange(self.start[i], self.start[i] + self.count[i]) for i in sel]).astype(np.int64)


def auto_window(toa: np.ndarray) -> float:
    """Ventana de haz automática: 10 × DTOA media entre los percentiles 70-80 (scn_haz.m)."""
    d = np.diff(np.asarray(toa, dtype=float))
    _, _, n = margdat(d, 0, (70, 80))
    return float(10 * np.mean(d[n])) if n.size else float(10 * np.mean(d))


def scn_haz(toa: np.ndarray, window: float | None = None, min_pulses: int = 5) -> Beams:
    toa = np.asarray(toa, dtype=float)
    if toa.size < 2:
        return Beams(np.empty(0, int), np.empty(0, int), 0.0)
    vt = auto_window(toa) if not window else float(window)
    b = np.concatenate(([0], (np.diff(toa) <= vt).astype(int), [0]))
    db = np.diff(b)
    ini = np.nonzero(db > 0)[0]
    fin = np.nonzero(db < 0)[0]
    npul = fin - ini + 1
    keep = npul > (min_pulses - 1)
    return Beams(ini[keep], npul[keep], vt)


@dataclass
class BeamParams:
    toa: np.ndarray        # s, instante del máximo
    pa: np.ndarray         # V, amplitud máxima
    width: np.ndarray      # s, anchura a -Uhz dB
    beam: np.ndarray       # índice del haz en Beams


def scn_par(toa: np.ndarray, pa: np.ndarray, beams: Beams, uhz_db: float = 3.0) -> BeamParams:
    """Parámetros de cada haz (scn_par.m).

    Correcciones respecto al original:
    * la anchura se mide entre el primer y el último pulso por encima del
      umbral (el original la medía desde el primer pulso del haz, aunque
      estuviera por debajo del umbral);
    * se descartan los haces cortados por el principio o el final de la
      captura: su máximo no es el del lóbulo y daban periodos falsos.
    """
    toa = np.asarray(toa, dtype=float)
    pa = np.asarray(pa, dtype=float)
    uhz = 10 ** (-uhz_db / 10)
    T, A, W, B = [], [], [], []
    for k in range(len(beams)):
        s, c = beams.start[k], beams.count[k]
        if len(beams) > 3 and (s == 0 or s + c >= toa.size):
            continue
        t = toa[s:s + c] / 1e6
        a = pa[s:s + c]
        imx = int(np.argmax(a))
        n = np.nonzero(a >= uhz * a[imx])[0]
        if n.size and t[imx] != 0:
            T.append(t[imx]); A.append(a[imx]); W.append(t[n[-1]] - t[n[0]]); B.append(k)
    return BeamParams(np.array(T), np.array(A), np.array(W), np.array(B, dtype=int))


def scn_dft(toa_scn: np.ndarray, res: float = 0.01, lim=(1 / 60, 5.0), esp: float = 25):
    """DFT de la secuencia de máximos de haz (scn_dft.m). Devuelve (fscan, H, f)."""
    toa_scn = np.asarray(toa_scn, dtype=float)
    lo, hi = min(lim), max(lim)
    if not np.isfinite(hi):
        hi = 5.0
    f = np.arange(lo, hi + res / 2, res)
    if toa_scn.size < 2:
        return None, np.zeros(f.size), f
    t = np.empty(2 * toa_scn.size)
    mids = np.convolve(toa_scn, [0.5, 0.5])[:toa_scn.size]       # filter([.5 .5],1,toa)
    t[0::2], t[1::2] = mids, toa_scn
    a = np.zeros(t.size)
    a[1::2] = 1.0 / toa_scn.size
    a -= a.mean()
    sa = np.std(a, ddof=1)
    H = np.abs(dft(t, a, f)) / (sa ** 2 if sa else 1) / a.size ** 2
    Hm = H * (H >= (1 - esp / 100) * H.max())
    pk = np.nonzero(filtmax(Hm, 3, 1) > 0)[0]
    return (float(f[pk[0]]) if pk.size else None), H, f


@dataclass
class ScanResult:
    tipo: str = "NO SCAN"
    periodo: float | None = None          # s
    rate: float | None = None             # Hz (vueltas/s)
    ancho_haz: float | None = None        # s
    ancho_haz_grados: float | None = None
    niveles: np.ndarray = field(default_factory=lambda: np.empty((0, 2)))   # [periodo s, %]
    hist_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    hist_x: np.ndarray = field(default_factory=lambda: np.empty(0))
    dft_f: np.ndarray = field(default_factory=lambda: np.empty(0))
    dft_h: np.ndarray = field(default_factory=lambda: np.empty(0))
    fscan_dft: float | None = None
    beams: Beams | None = None
    params: BeamParams | None = None


SCAN_DEFAULTS = dict(Mx=60.0, mn=0.05, esp=10.0, res=0.1, ventana=None, uhz=3.0, min_pulsos=5, debiles_db=6.0)


def res_scn(toa: np.ndarray, pa: np.ndarray, p: dict | None = None,
            beams_subset: np.ndarray | None = None) -> ScanResult:
    """Análisis completo de scan (res_scn.m + scn_tipo.m + scn_hist.m)."""
    p = {**SCAN_DEFAULTS, **(p or {})}
    out = ScanResult()
    toa = np.asarray(toa, dtype=float)
    pa = np.asarray(pa, dtype=float)
    if toa.size < 3 or pa.size != toa.size:
        return out
    beams = scn_haz(toa, p["ventana"], int(p["min_pulsos"]))
    out.beams = beams
    if len(beams) <= 2:
        return out
    bp = scn_par(toa, pa, beams, p["uhz"])
    if beams_subset is not None:
        m = np.isin(bp.beam, beams_subset)
        bp = BeamParams(bp.toa[m], bp.pa[m], bp.width[m], bp.beam[m])
    if p.get("debiles_db") and bp.pa.size >= 3:
        # Mejora de PULPRO: fuera los «haces» débiles (flancos o lóbulos secundarios
        # que cruzan la sensibilidad), que daban periodos falsos. 0 = como el original.
        m = bp.pa >= np.median(bp.pa) * 10 ** (-p["debiles_db"] / 20)
        bp = BeamParams(bp.toa[m], bp.pa[m], bp.width[m], bp.beam[m])
    out.params = bp
    if bp.toa.size < 3:
        return out
    w = res_dat(bp.width, p["res"])
    if w.ok:
        out.ancho_haz = float(w.levels[np.argmax(w.levels[:, 1]), 0])
    # scn_tipo: DFT (indicativa) e histograma de periodos
    Mx, mn = max(p["Mx"], p["mn"]), min(p["Mx"], p["mn"])
    fscn, H, f = scn_dft(bp.toa, p["res"] * 0.1, (1 / Mx, 5.0 if mn == 0 else 1 / mn), p["esp"])
    out.dft_f, out.dft_h, out.fscan_dft = f, H, fscn
    if fscn is None:
        return out
    d = np.diff(bp.toa)
    mx, mnn, n = margdat(d, 1, (Mx, mn))
    if n.size == 0:
        out.tipo = "NO SCAN"
        return out
    d = d[n]
    N = int(np.ceil((mx - mnn) / p["res"]))
    N = max(N + (1 if N % 2 == 0 else 0), 1)
    Hmx, Xmx, porc, h, x, _ = hist_max(d, N, 5, p["esp"])
    out.hist_h, out.hist_x = h, x
    out.niveles = np.column_stack([Xmx, porc]) if Xmx.size else np.empty((0, 2))
    if Xmx.size == 0:
        return out
    if Xmx.size == 1:
        out.tipo, out.periodo = "CIRCULAR", float(Xmx[0])
    elif Xmx.size == 2:
        out.tipo, out.periodo = "SECTORIAL", float(Xmx.sum())
    else:
        out.tipo = "DESCONOCIDO"
    if out.periodo:
        out.rate = 1.0 / out.periodo
        if out.ancho_haz is not None:
            out.ancho_haz_grados = 360.0 * out.ancho_haz / out.periodo
    return out


def scn_shapes(toa: np.ndarray, pa: np.ndarray, beams: Beams, which: np.ndarray | None = None, order: int = 7):
    """Formas de los lóbulos (scn_shapes.m): curvas por haz en dB y ajuste polinómico.

    Devuelve (lista de (t_s, a_dB) por haz, (t_s, ajuste_dB)).
    """
    toa = np.asarray(toa, dtype=float)
    pa = np.asarray(pa, dtype=float)
    sel = np.arange(len(beams)) if which is None else np.asarray(which, dtype=int)
    curves, xs, ys = [], [], []
    for k in sel:
        s, c = beams.start[k], beams.count[k]
        t = toa[s:s + c] - np.mean(toa[s:s + c])
        a = filtmed(pa[s:s + c], 5)
        xs.append(t); ys.append(a)
        with np.errstate(divide="ignore"):
            curves.append((t / 1e6, 10 * np.log10(np.clip(a, 1e-12, None))))
    if not xs:
        return curves, (np.empty(0), np.empty(0))
    x, y = np.concatenate(xs), np.concatenate(ys)
    try:
        sc = max(np.abs(x).max(), 1e-12)
        coef = np.polyfit(x / sc, y, min(order, max(x.size - 1, 0)))
        xx = np.sort(x)
        fit = np.polyval(coef, xx / sc)
        return curves, (xx / 1e6, 10 * np.log10(np.clip(fit, 1e-12, None)))
    except (np.linalg.LinAlgError, ValueError):
        return curves, (np.empty(0), np.empty(0))
