"""Preprocesado de señal bruta → descriptores de pulso (PDW).

Porta el preprocesado automático de SITRADISER (apppreprocesado.m, PrepLcry.m, prep_tek.m,
preppda.m) y sus funciones de estimación (Preptek/am_estpw.m, am_estpa.m, fm_estpf.m,
tools_dsp/filtsuav.m). Recorre los segmentos de una captura AM/FM (LeCroy, Tektronix, PDA,
Tektronix PARDO), detecta los pulsos en la envolvente AM y estima:

* TOA = instante de disparo del segmento + flanco de subida / Fm
* PW  = (flanco de bajada − flanco de subida) / Fm
* PA  = máximo de la envolvente en el pulso
* PF  = sintonía de RF + media de la FM en el pulso (si hay canal FM)
* TTC y PBW opcionales con el análisis intrapulso (ana_intra) sobre I/Q o FI de 160 MHz

El resultado es el «índice» .mcm que acompaña a la señal: ``info.name`` = fichero AM, para que
el análisis intrapulso y de pendientes encuentren después la señal.

Parámetros (como los deslizadores del original, en µs):

``fm``      frecuencia de muestreo de trabajo (MHz); se diezma tomando 1 de cada D muestras.
``suav``    longitud del filtro de suavizado de la envolvente.
``unir``    separación máxima para unir dos detecciones en un pulso.
``espureo`` duración máxima de una detección para descartarla como espúrea.
``umbral``  umbral absoluto; 0 = 70 % del máximo de cada segmento (automático).
``blanqueo`` eleva la envolvente al cuadrado para realzar los pulsos (casilla «Blanking»).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from pulpro.core.pdw import PDWSet


def filtsuav(x: np.ndarray, n: int) -> np.ndarray:
    """Media móvil centrada de ``n`` muestras con bordes de ventana menguante (filtsuav.m, tf=1)."""
    x = np.asarray(x, dtype=float)
    L = x.size
    if n <= 1 or L < n:
        return x.copy()
    m, M = n // 2, -(-n // 2)
    c = np.concatenate(([0.0], np.cumsum(x)))
    y = np.zeros(L)
    i = np.arange(1, m + 1)                                     # y(i) = mean(x(1:2i-1))
    y[i - 1] = c[2 * i - 1] / (2 * i - 1)
    i = np.arange(M, L - M + 1)                                 # y(i) = mean(x(i-m:i+m))
    y[i - 1] = (c[i + m] - c[i - m - 1]) / (2 * m + 1)
    i = np.arange(L - m, L + 1)                                 # y(i) = mean(x(i-(L-i):L))
    a = i - (L - i)
    y[i - 1] = (c[L] - c[a - 1]) / (L - a + 1)
    return y


def am_estpw(p_am: np.ndarray, fm: float, suav: float = 0.0, unir: float = 0.0, espureo: float = 0.0,
             blanqueo: bool = False, umbral: float = 0.0):
    """Detección de pulsos en la envolvente (am_estpw.m).

    Devuelve (mrci, mrcf, pw, envolvente filtrada, umbral) con mrci/mrcf como índices de MATLAB
    (base 1) del flanco de subida y de bajada.
    """
    S = int(np.floor(suav * fm))
    if S % 2 == 0:
        S += 1
    pf = filtsuav(p_am, S)
    if blanqueo:
        mx = np.max(p_am)
        pf = pf ** 2 / mx if mx else pf ** 2
    umb = np.max(pf) * 0.70 if umbral == 0 else umbral
    P = (pf > umb).astype(float)
    d = np.diff(P)
    mrci = np.flatnonzero(d > 0) + 1                             # find(diff(P)>0), base 1
    mrcf = np.flatnonzero(d < 0) + 1
    empty = (np.empty(0, int), np.empty(0, int), np.empty(0), pf, umb)
    if mrci.size == 0 or mrcf.size == 0:
        return empty
    if mrci[0] > mrcf[0]:
        mrcf = mrcf[1:]
    if mrci.size > mrcf.size:
        mrci = mrci[:-1]
    if mrci.size == 0:
        return empty
    L = pf.size
    def first(seg: np.ndarray, le: bool, thr: float) -> int:
        """Primer índice de ``seg`` con seg <= thr (le) o seg >= thr; −1 si no hay. Busca en ventanas
        crecientes: el cruce suele estar junto al flanco (evita recorrer todo el bloque por pulso)."""
        n, lo, w = seg.size, 0, 64
        while lo < n:
            part = seg[lo:lo + w]
            k = np.flatnonzero(part <= thr if le else part >= thr)
            if k.size:
                return lo + int(k[0])
            lo += w
            w *= 4
        return -1

    for i in range(mrci.size):                                  # ajuste fino al 70 % del máximo del pulso
        a, b = int(mrci[i]), int(mrcf[i])                        # índices base 1, como los while de MATLAB
        mxp = np.max(pf[a - 1:b]) * 0.7
        if umb > mxp:
            if a > 2:                                           # while pf(a) > mxp && a-1 > 1: a--
                k = first(pf[1:a][::-1], True, mxp)
                a = a - k if k >= 0 else 2
            if b < L - 1:                                       # while pf(b) > mxp && b+1 < L: b++
                k = first(pf[b - 1:L - 1], True, mxp)
                b = b + k if k >= 0 else L - 1
        elif umb < mxp:
            if a < L - 1:                                       # while pf(a) < mxp && a+1 < L: a++
                k = first(pf[a - 1:L - 1], False, mxp)
                a = a + k if k >= 0 else L - 1
            k = first(pf[:b][::-1], False, mxp)                 # while pf(b) < mxp && b+1 > 1: b--
            b = b - k if k >= 0 else 1
        mrci[i], mrcf[i] = a, b
    Mu = int(np.floor(unir * fm))                               # unión de detecciones cercanas
    if Mu >= 0 and mrci.size > 1:
        join = (mrci[1:] - mrcf[:-1]) <= Mu
        keep_i = np.concatenate(([True], ~join))
        keep_f = np.concatenate((~join, [True]))
        mrci, mrcf = mrci[keep_i], mrcf[keep_f]
    E = int(np.floor(espureo * fm))                             # supresión de espúreos
    if E > 0:
        ok = (mrcf - mrci + 1) > E
        mrci, mrcf = mrci[ok], mrcf[ok]
    pw = (mrcf - mrci) / fm
    return mrci, mrcf, pw, pf, umb


def am_estpa(p_am: np.ndarray, mrci, mrcf) -> np.ndarray:
    return np.array([np.max(p_am[a - 1:b]) for a, b in zip(mrci, mrcf)])


def fm_estpf(p_fm: np.ndarray, mrci, mrcf) -> np.ndarray:
    return np.array([np.mean(p_fm[a - 1:b]) for a, b in zip(mrci, mrcf)])


@dataclass
class PrepParams:
    fm: float | None = None            # MHz de trabajo (None = la de la captura)
    suav: float = 0.0                  # µs
    unir: float = 0.0                  # µs
    espureo: float = 0.0               # µs
    umbral: float = 0.0                # 0 = automático (70 % del máximo de cada segmento)
    blanqueo: bool = False
    seg_ini: int = 1
    seg_num: int | None = None         # None = hasta el final
    seg_paso: int = 1
    calc_pf: bool = True
    calc_ttc: bool = False             # TTC y PBW con ana_intra (lento)


@dataclass
class PrepResult:
    toa: list = field(default_factory=list)
    pa: list = field(default_factory=list)
    pw: list = field(default_factory=list)
    pf: list = field(default_factory=list)
    ttc: list = field(default_factory=list)
    pbw: list = field(default_factory=list)
    segment: list = field(default_factory=list)
    segmentos: int = 0
    toa_no_monotono: int = 0
    abortado: bool = False


def _am_scale(sig) -> float:
    """Normalización de la AM de LeCroy (lcry_lee con norm=2): divide por Escala/2 − Offset."""
    c = sig.channels.get("AM")
    if c is not None and c.fmt == "lecroy":
        d = c.header["Escala_n"] / 2 - c.header["Offset_n"]
        return 1.0 / d if d else 1.0
    return 1.0


def preprocess(sig, p: PrepParams | None = None, progress: Callable[[int, int], bool] | None = None,
               traza: Callable[[int, np.ndarray, np.ndarray, float, np.ndarray, np.ndarray], None] | None = None
               ) -> PrepResult:
    """Extrae los PDW de una captura segmentada (``pulpro.io.signal.SignalFile``).

    ``progress(k, total)`` puede devolver True para abortar. ``traza`` recibe cada segmento
    procesado (k, envolvente, envolvente filtrada, umbral, mrci, mrcf) para dibujarlo.
    """
    p = p or PrepParams()
    if not sig.has("AM"):
        raise ValueError("La captura no tiene canal AM: no se pueden detectar pulsos")
    c_am = sig.channels["AM"]
    fm_cap = c_am.Fm
    D = 1 if not p.fm else max(1, int(np.floor(fm_cap / p.fm)))
    fm = fm_cap / D
    rf = sig.RF or 0.0
    scale = _am_scale(sig)
    calc_pf = p.calc_pf and sig.has("FM")
    calc_ttc = p.calc_ttc and sig.can_iq()
    if calc_ttc:
        from pulpro.analysis import intra as IN
    nseg = c_am.NSeg
    last = nseg if p.seg_num is None else min(p.seg_ini + (p.seg_num - 1) * p.seg_paso, nseg)
    segs = list(range(max(1, p.seg_ini), last + 1, max(1, p.seg_paso)))
    te = sig.te()
    r = PrepResult()
    for j, k in enumerate(segs):
        if progress and j % 10 == 0 and progress(j, len(segs)):
            r.abortado = True
            break
        am = sig.read("AM", k)[::D] * scale
        am[0] = 0.0                                             # pulsos cortados al principio o al final
        am[-1] = 0.0
        mi, mf, pw, env, umb = am_estpw(am, fm, p.suav, p.unir, p.espureo, p.blanqueo, p.umbral)
        if traza:
            traza(k, am, env, umb, mi, mf)
        r.segmentos += 1
        if mi.size == 0:
            continue
        toa = (mi / fm) + te[k - 1]
        if r.toa and toa[0] < r.toa[-1]:
            r.toa_no_monotono += 1
        r.toa.extend(toa)
        r.pw.extend(pw)
        r.pa.extend(am_estpa(am, mi, mf))
        r.segment.extend([k] * mi.size)
        if calc_pf:
            fmv = sig.read("FM", k)[::D]
            r.pf.extend(fm_estpf(fmv, mi, mf) + rf)
        if calc_ttc:
            for t, w, f in zip(toa, pw, (r.pf[-mi.size:] if calc_pf else [rf] * mi.size)):
                try:
                    s, fmi, _ = sig.iq(t, w, f, nseg=k)
                    R = max(1, int(np.floor(fmi / 50)))
                    fps = 0.0
                    if R > 1:
                        s, fps = IN.cond_pulso(s, R)
                        fps *= fmi
                    d = IN.ana_intra(s, fmi / R, 0.5, False, 0.05, 2.0, 0.0)
                    r.ttc.append(float(d.ttc))
                    r.pbw.append(float(d.f_max - d.f_min))
                    if calc_pf:
                        r.pf[len(r.ttc) - 1] = d.f_med + fps + rf
                except Exception:                               # noqa: BLE001 - pulso demasiado corto, etc.
                    r.ttc.append(np.nan)
                    r.pbw.append(np.nan)
    if progress:
        progress(len(segs), len(segs))
    return r


def to_pdwset(r: PrepResult, sig, source: str = "", params: PrepParams | None = None) -> PDWSet:
    import dataclasses
    import os
    c_am = sig.channels["AM"]
    data = {"toa": np.array(r.toa), "pa": np.array(r.pa), "pw": np.array(r.pw)}
    if r.pf:
        data["pf"] = np.array(r.pf)
    if r.ttc and len(r.ttc) == len(r.toa):
        data["ttc"] = np.array(r.ttc)
        data["pbw"] = np.array(r.pbw)
    info = {"Tipo": sig.fmt, "name": os.path.basename(c_am.path), "fichero_am": os.path.basename(c_am.path),
            "formato": f"Preprocesado de {sig.fmt}", "RF": sig.RF, "segmentos_procesados": r.segmentos,
            "parametros_preprocesado": dataclasses.asdict(params) if params else None,
            "toa_no_monotonos": r.toa_no_monotono}
    for k in ("Fecha", "Hora"):
        if c_am.header.get(k):
            info[k] = c_am.header[k]
    if sig.fmt == "Continua":
        info["fichero_senal"] = sig.path
        info["Tipo"] = "Grabación continua"
    return PDWSet(data=data, info=info, source=source or os.path.splitext(c_am.path)[0] + ".mcm")


# ================================================= grabaciones continuas (receptor ESM)
def noise_level(sig, blocks: int = 16, n: int = 1 << 16) -> float:
    """Nivel de ruido de la envolvente: mediana de |x| en tramos repartidos por la grabación."""
    N = sig.cont.n
    vals = []
    for k in range(blocks):
        a = int(k * max(0, N - n) / max(blocks - 1, 1))
        vals.append(float(np.median(np.abs(sig.baseband(a, min(N, a + n))))))
    return float(np.median(vals)) if vals else 0.0


def preprocess_continuous(sig, p: PrepParams | None = None, progress=None, umbral_db: float = 12.0,
                          pw_max_us: float = 1000.0, block: int = 1 << 20) -> PrepResult:
    """PDW de una grabación continua I/Q o real en FI (``SignalFile`` de formato «Continua»).

    La envolvente es |I + jQ|. Como en una grabación continua hay tramos sin pulsos, el umbral
    automático no es el 70 % del máximo (eso sirve cuando cada segmento lleva un pulso, como en
    LeCroy) sino ``umbral_db`` sobre el nivel de ruido; con ``p.umbral`` > 0 se usa ese valor
    absoluto. Se procesa por bloques solapados ``pw_max_us`` para no cortar pulsos: cada pulso
    se asigna al bloque en el que empieza. TOA = muestra del flanco de subida / fs; PF = RF de
    sintonía + frecuencia media del pulso (fase media entre muestras consecutivas).
    """
    from scipy.ndimage import uniform_filter1d  # noqa: F401  (disponible para el suavizado)
    p = p or PrepParams()
    fs = sig.Fm                                                  # MHz
    N = sig.cont.n
    D = 1 if not p.fm else max(1, int(np.floor(fs / p.fm)))
    fmd = fs / D
    ov = int(np.ceil(pw_max_us * fs)) + 64
    hop = max(block - ov, 1 << 14)
    thr = p.umbral if p.umbral > 0 else noise_level(sig) * 10 ** (umbral_db / 20)
    rf = sig.RF or 0.0
    calc_ttc = p.calc_ttc
    if calc_ttc:
        from pulpro.analysis import intra as IN
    r = PrepResult()
    starts = list(range(0, N, hop))
    for j, a in enumerate(starts):
        if progress and j % 4 == 0 and progress(j, len(starts)):
            r.abortado = True
            break
        b0 = max(0, a - 16)                                      # margen para ver el flanco en la frontera
        z = sig.baseband(b0, min(N, a + hop + ov))
        env = np.abs(z)[::D]
        env[0] = env[-1] = 0.0
        mi, mf, pw, _pf, _u = am_estpw(env, fmd, p.suav, p.unir, p.espureo, p.blanqueo, thr)
        r.segmentos += 1
        if mi.size == 0:
            continue
        s0 = b0 + (mi - 1) * D                                   # muestra absoluta del flanco de subida
        s1 = b0 + (mf - 1) * D
        last = a + hop >= N
        keep = (s0 >= a) & (s0 < a + hop) & ((s1 < b0 + z.size - 2) | last)
        for i in np.flatnonzero(keep):
            i0, i1 = int(s0[i] - b0), int(s1[i] - b0)
            seg = z[i0:max(i1, i0 + 2)]
            r.toa.append(s0[i] / fs)
            r.pw.append(float(pw[i]))
            r.pa.append(float(np.max(np.abs(seg))))
            ph = np.angle(np.sum(seg[1:] * np.conj(seg[:-1])))
            r.pf.append(rf + ph / (2 * np.pi) * fs)
            r.segment.append(j + 1)
            if calc_ttc:
                try:
                    d = IN.ana_intra(seg, fs, 0.5, False, 0.05, 2.0, 0.0)
                    r.ttc.append(float(d.ttc))
                    r.pbw.append(float(d.f_max - d.f_min))
                except Exception:                                # noqa: BLE001
                    r.ttc.append(np.nan)
                    r.pbw.append(np.nan)
    if progress:
        progress(len(starts), len(starts))
    return r
