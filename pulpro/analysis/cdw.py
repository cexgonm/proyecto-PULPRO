"""Extracción de descriptores NG-CDW de una grabación continua (señales LPI, FMCW, CW modulada).

Mejora de PULPRO (SITRADISER no tenía nada parecido): convierte una grabación continua en una
lista de eventos NG-CDW, uno por chirp o, si la señal no tiene chirps, uno por ventana.

Método, por bloques del fichero (sirve para grabaciones de gigabytes):

1. **Ley de frecuencia.** Frecuencia instantánea promediada en grupos de D muestras, como
   arg Σ z[n+1]·z*[n]. Es robusta al ruido y no necesita desenrollar la fase. D se elige
   automáticamente para tener unos 400 puntos por periodo de la modulación, y la cadencia sale
   del pico del espectro de la ley de frecuencia.
2. **Segmentación.**
   * Se corta en los saltos de frecuencia: el retroceso de la rampa y los escalones.
   * Se corta en los puntos de giro, con su prominencia: triángulo y senoide.
   * Se corta donde la señal desaparece; cada tramo con señal es un burst.
   * El primer y el último tramo de cada bloque están incompletos y se descartan; el bloque
     siguiente empieza antes del último tramo.
3. **Medida de cada chirp.** Ajuste lineal de la ley de frecuencia:
   * frecuencia inicial y final, ancho y pendiente;
   * ``slope_deviation_pct``: el residuo rms del ajuste respecto al ancho, en %.
   * Las fronteras de un triángulo se refinan con el corte de las dos rectas.
4. **Forma de onda** (CDW_FREQ_MOD.waveform_type), por mayoría de los tramos del bloque:
   * todos planos → stepped-FM;
   * rectas alternas → triangular;
   * rectas de un mismo signo → rampa;
   * curvas que ajustan a una senoide → sinusoidal;
   * otras curvas → NLFM.
   Sin modulación de frecuencia, ventanas: CW, BPSK (7) o polifásico (8), según el orden de PSK
   detectado. Con PSK se graban los saltos de fase (CDW_PHASE_JUMPS).
5. **Fase** (perfil C). Se quita a la señal la fase del modelo de frecuencia ajustado; la
   media da la fase inicial y la dispersión el ruido de fase. La coherencia es |media| / media
   de |·|.
6. **Potencia y SNR.**
   * PA: potencia media en dBm sobre 50 Ω. Es relativa: la grabación no está calibrada.
   * SNR: estimador M2M4, válido para señales de envolvente constante.

Las frecuencias se dan en RF (RF − FI + f, como en el análisis CW). Los TOA se cuentan en ns
desde ``t0_ns``, el instante UTC de la muestra 0 si se conoce; si no, 0.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import median_filter
from scipy.signal import find_peaks, hilbert

from pulpro.analysis import cw as C
from pulpro.io.ngcdw import JUMP, WAVEFORMS, CDWSet

MAX_EVENTS = 2_000_000


@dataclass
class CdwCfg:
    decim: int = 0                 # muestras por punto de la ley de frecuencia (0 = automático)
    ventana_s: float = 0.0         # ventana de los eventos sin chirps (0 = automático)
    if_law_pts: int = 0            # puntos de CDW_IF_LAW por evento (0 = no se graba; perfil C)
    max_saltos: int = 256          # saltos de fase por evento (CDW_PHASE_JUMPS)
    bloque: int = 1 << 22          # muestras por bloque de proceso
    umbral_rel: float = 0.3        # señal presente si la amplitud supera este factor del percentil 95
    huella: bool = True            # CDW_FINGERPRINT (perfil C)


# ------------------------------------------------------------------ utilidades
def freq_law(z: np.ndarray, fs: float, D: int):
    """(t centro de cada grupo en muestras, f Hz, amplitud rms) con D muestras por punto."""
    m = (z.size - 1) // D
    if m <= 0:
        return np.empty(0), np.empty(0), np.empty(0)
    n = m * D
    p = (z[1:n + 1] * np.conj(z[:n])).reshape(m, D).sum(1)
    f = np.angle(p) * fs / (2 * np.pi)
    a = np.sqrt((np.abs(z[:n]) ** 2).reshape(m, D).mean(1))
    return np.arange(m) * D + D / 2, f, a


def snr_m2m4(z: np.ndarray) -> float:
    """SNR (dB) con el estimador M2M4 para señal compleja de envolvente constante."""
    p = np.abs(z) ** 2
    m2, m4 = p.mean(), (p ** 2).mean()
    s = 2 * m2 ** 2 - m4
    if s <= 0:
        return np.nan
    s = np.sqrt(s)
    return float(10 * np.log10(s / max(m2 - s, 1e-30 * m2))) if m2 > s else 60.0


def _law_noise(f: np.ndarray) -> tuple[float, float]:
    """(excursión R, ruido por punto) de una ley de frecuencia."""
    fm = median_filter(f, 5)
    R = float(np.percentile(fm, 99) - np.percentile(fm, 1))
    return R, float(1.48 * np.median(np.abs(np.diff(f))) / np.sqrt(2)) + 1e-12


def auto_decim(z: np.ndarray, fs: float) -> tuple[int, float]:
    """(D, cadencia Hz) a partir de un tramo: unos 400 puntos por periodo de la modulación y, si
    hay ruido, más muestras por punto (hasta dejar 40 puntos por periodo)."""
    for D0 in (4, 16, 64, 256):
        _t, f, _a = freq_law(z, fs, D0)
        if f.size < 64:
            return 1, 0.0
        R, noise = _law_noise(f)
        if R > max(8 * noise, 2e-3 * fs):
            break
    else:
        return 4, 0.0
    _f, _S, rate = C.modulation_spectrum(median_filter(f, 3), fs / D0, 1 << 16)
    if rate <= 0:
        return D0, 0.0
    D = int(np.clip(round(fs / rate / 400), 1, 1 << 16))
    Dmax = max(1, int(fs / rate / 40))
    for _ in range(4):                                          # ruido por punto ≤ R/200
        _t, f, _a = freq_law(z, fs, D)
        if f.size < 64:
            break
        R, noise = _law_noise(f)
        if noise <= R / 200 or D >= Dmax:
            break
        D = int(min(Dmax, max(D + 1, np.ceil(D * (noise / (R / 200)) ** 2))))
    return D, float(rate)


def _refine_edge(z: np.ndarray, tc: float, D: int, thr: float, rising: bool) -> float:
    """Muestra en la que la amplitud (media móvil corta) cruza el umbral cerca de tc."""
    w0, w1 = int(max(0, tc - 2 * D)), int(min(z.size, tc + 2 * D))
    if w1 - w0 < 4:
        return tc
    L = max(1, D // 8)
    a = np.sqrt(np.convolve(np.abs(z[w0:w1]) ** 2, np.ones(L) / L, "same"))
    above = a > thr
    k = np.nonzero(above if rising else ~above)[0]
    if rising:
        return float(w0 + k[0]) if k.size else tc
    k = k[k > 0]                                               # primera muestra sin señal tras haberla
    k = k[above[k - 1]] if k.size else k
    return float(w0 + k[0]) if k.size else tc


def _refine_jump(z: np.ndarray, tc: float, D: int, fa: float, fb: float, fs: float) -> float:
    """Instante (muestra) de un salto de frecuencia de fa a fb cerca de tc: escalón que mejor ajusta
    los fasores z[n+1]·z*[n] normalizados (sin problemas de ambigüedad de ±π)."""
    w0 = int(max(0, tc - 1.5 * D - 2))
    w1 = int(min(z.size - 1, tc + 1.5 * D + 2))
    if w1 - w0 < 3:
        return tc
    p = z[w0 + 1:w1 + 1] * np.conj(z[w0:w1])
    p = p / np.maximum(np.abs(p), 1e-30)
    ea, eb = np.exp(2j * np.pi * fa / fs), np.exp(2j * np.pi * fb / fs)
    g = np.real(p * np.conj(eb)) - np.real(p * np.conj(ea))   # coste de asignar la muestra a «antes»
    cs = np.concatenate([[0.0], np.cumsum(g)])
    return float(w0 + int(np.argmin(cs)) + 0.5)


def _sine_fit(t: np.ndarray, f: np.ndarray) -> float:
    """Residuo relativo del ajuste de medio periodo de coseno (de un extremo al otro)."""
    if t.size < 6:
        return 1.0
    u = (t - t[0]) / max(t[-1] - t[0], 1e-30)
    A = np.column_stack([np.ones_like(u), np.cos(np.pi * u)])
    c, *_ = np.linalg.lstsq(A, f, rcond=None)
    r = f - A @ c
    return float(np.sqrt(np.mean(r ** 2)) / max(abs(2 * c[1]), 1e-30))


# ------------------------------------------------------------------ segmentación
@dataclass
class _Seg:
    a: int                  # índices (puntos de la ley de frecuencia) [a, b)
    b: int
    t0: float               # inicio y fin en muestras del bloque
    t1: float
    k: float = 0.0          # pendiente Hz/muestra
    c: float = 0.0          # f en t0
    rel: float = 0.0        # residuo relativo
    kind: str = ""          # "plano" · "recta" · "curva"
    edge_l: bool = False    # frontera real (señal que aparece) o corte de bloque
    edge_r: bool = False
    turn_l: bool = False    # frontera en un punto de giro
    jump_l: bool = False    # frontera en un salto de frecuencia
    f_l: float = np.nan     # frecuencia en el vértice de la izquierda y de la derecha (puntos de giro)
    f_r: float = np.nan


def _segments(t, f, a, D, thr_amp, R, noise, z=None, fs=1.0) -> list[_Seg]:
    on = a > thr_amp
    fm = median_filter(f, 5)
    jt = max(0.08 * R, 8 * noise)
    i = 0
    runs = []
    while i < on.size:                           # tramos con señal
        if not on[i]:
            i += 1
            continue
        j = i
        while j < on.size and on[j]:
            j += 1
        runs.append((i, j))
        i = j
    segs: list[_Seg] = []
    for r0, r1 in runs:
        x = fm[r0:r1]
        if x.size < 8:
            continue
        cut = {r0: "borde", r1: "borde"}
        jumps = set(np.nonzero(np.abs(np.diff(x)) > jt)[0].tolist())
        for k in sorted(jumps):                  # un punto que mezcla los dos niveles da dos saltos seguidos
            if k - 1 not in jumps and 2 <= k + 1 <= x.size - 2:   # no en el punto del borde (señal a medias)
                cut.setdefault(r0 + k + 1, "salto")
        idx = sorted(cut)
        for s0, s1 in zip(idx[:-1], idx[1:]):    # puntos de giro dentro de cada tramo sin saltos
            y = fm[s0:s1]
            if y.size < 9:
                continue
            for sgn in (1, -1):
                pk, _ = find_peaks(sgn * y, prominence=0.4 * R, distance=4)
                for p in pk:
                    if 4 <= p <= y.size - 5:                  # lejos de los cortes (puntos a medias)
                        cut[s0 + int(p)] = "giro"
        idx = sorted(cut)
        tv, fv = {}, {}                          # vértice de cada punto de giro (parábola de 5 puntos)
        for c_ in idx:
            if cut[c_] == "giro":
                q = np.arange(max(r0, c_ - 2), min(r1, c_ + 3))
                tv[c_], fv[c_] = t[c_] - D / 2, float(f[c_])
                if q.size >= 3:
                    A = np.polyfit(t[q] - t[c_], f[q], 2)
                    if A[0] != 0:
                        dv = float(np.clip(-A[1] / (2 * A[0]), -D, D))
                        tv[c_], fv[c_] = t[c_] + dv, float(np.polyval(A, dv))
        for s0, s1 in zip(idx[:-1], idx[1:]):
            lt, rt = cut[s0], cut[s1]
            a0 = s0 + {"salto": 1, "giro": 2, "borde": 1}.get(lt, 0)   # el punto del salto, del vértice o
            a1 = s1 - {"salto": 1, "giro": 1, "borde": 1}.get(rt, 0)   # del borde mezcla: fuera del ajuste
            if a1 - a0 < 4:
                continue
            seg = _Seg(a0, a1, s0 * D, s1 * D, turn_l=lt == "giro", jump_l=lt == "salto",
                       edge_l=lt == "borde" and s0 > 0 and not on[s0 - 1],      # la señal aparece aquí
                       edge_r=rt == "borde" and s1 < on.size and not on[s1])    # y desaparece aquí
            if seg.edge_l and z is not None:                   # la señal aparece: cruce del umbral
                seg.t0 = _refine_edge(z, s0 * D, D, thr_amp, True)
            if seg.edge_r and z is not None:
                seg.t1 = _refine_edge(z, s1 * D, D, thr_amp, False)
            if lt == "salto":                                  # el salto cae dentro del punto s0
                seg.t0 = s0 * D + D / 2
            elif lt == "giro":
                seg.t0, seg.f_l = tv[s0], fv[s0]
            if rt == "salto":
                seg.t1 = s1 * D + D / 2
            elif rt == "giro":
                seg.t1, seg.f_r = tv[s1], fv[s1]
            segs.append(seg)
    for s in segs:                                             # ajuste lineal (y cúbico, para ver si es curva)
        tt, ff = t[s.a:s.b], f[s.a:s.b]
        u = tt - tt[0]
        k, c = np.polyfit(u, ff, 1)
        r = ff - (c + k * u)
        span = abs(k) * (tt[-1] - tt[0])
        s.k = float(k)
        s.c = float(c - k * (tt[0] - s.t0))                    # f en t0
        rms1 = float(np.sqrt(np.mean(r ** 2)))
        s.rel = rms1 / max(span, 1e-30)
        if span < 0.15 * R:
            s.kind = "plano"
        else:
            rms3 = float(np.sqrt(np.mean((ff - np.polyval(np.polyfit(u / max(u[-1], 1e-30), ff, 3),
                                                          u / max(u[-1], 1e-30))) ** 2))) if u.size > 8 else rms1
            s.kind = "curva" if (rms1 > 1.5 * rms3 and s.rel > 0.01) else "recta"
    for s, n in zip(segs[:-1], segs[1:]):                      # saltos: instante a nivel de muestra
        if z is not None and n.jump_l and abs(s.t1 - n.t0) < 1e-9:
            fa = s.c + s.k * (s.t1 - s.t0) if s.kind != "plano" else float(np.median(f[s.a:s.b]))
            fb = n.c if n.kind != "plano" else float(np.median(f[n.a:n.b]))
            tc = _refine_jump(z, n.t0, D, fa, fb, fs)
            n.c += n.k * (tc - n.t0)
            s.t1, n.t0 = tc, tc
    for s, n in zip(segs[:-1], segs[1:]):                      # vértices del triángulo: corte de rectas
        if n.turn_l and s.kind == n.kind == "recta" and s.k * n.k < 0:
            tc = (n.c - n.k * n.t0 - (s.c - s.k * s.t0)) / (s.k - n.k)
            if s.t0 < tc < n.t1:
                s.c, n.c = s.c, n.c + n.k * (tc - n.t0)
                s.t1, n.t0 = tc, tc
    return segs


def _waveform(segs: list[_Seg], t, f) -> int:
    kinds = [s.kind for s in segs]
    if not kinds:
        return 0
    n = len(kinds)
    if kinds.count("plano") > n / 2:
        return 4
    if kinds.count("recta") >= kinds.count("curva"):
        lin = [s for s in segs if s.kind == "recta"]
        alt = np.mean([a.k * b.k < 0 for a, b in zip(lin[:-1], lin[1:])]) if len(lin) > 1 else 0.0
        return 2 if alt > 0.7 else 1
    cur = [s for s in segs if s.kind == "curva"]
    sres = np.median([_sine_fit(t[s.a:s.b], f[s.a:s.b]) for s in cur])
    return 3 if sres < 0.06 else 5


# ------------------------------------------------------------------ medida
def _phase(z: np.ndarray, fs: float, f_model: np.ndarray) -> tuple[float, float, float, np.ndarray]:
    """Fase inicial (º), ruido de fase (º rms), coherencia y residuo (rad) tras quitar el modelo."""
    phi = 2 * np.pi * np.cumsum(f_model) / fs
    phi -= phi[0]
    b = z * np.exp(-1j * phi)
    if b.size >= 16:                  # deriva lenta que deja el error del modelo (frecuencia y pendiente):
        L = max(4, b.size // 64)      # parábola sobre la fase suavizada
        ang = np.unwrap(np.angle(np.convolve(b, np.ones(L) / L, "same")))
        n = np.arange(b.size) / b.size
        c = np.polyfit(n, ang, 2)
        b = b * np.exp(-1j * (np.polyval(c, n) - c[-1]))
    m = b.mean()
    r = np.angle(b * np.exp(-1j * np.angle(m)))
    coh = float(np.abs(m) / max(np.mean(np.abs(b)), 1e-30))
    return float(np.degrees(np.angle(m)) % 360), float(np.degrees(np.std(r))), coh, r


def _jumps(z: np.ndarray, fs: float, fc: float, order: int, smax: int) -> np.ndarray:
    """Saltos de fase de una señal PSK: instante (ns desde el inicio) y salto (º)."""
    n = np.arange(z.size)
    b = z * np.exp(-2j * np.pi * fc * n / fs)
    L = 4
    if b.size < 4 * L:
        return np.zeros(0, JUMP)
    k = np.ones(L) / L
    s = np.convolve(b, k, "valid")
    d = np.angle(s[L:] * np.conj(s[:-L]))                     # cambio de fase en L muestras
    big = np.abs(d) > np.radians(180 / order * 0.6)
    idx = []
    i = 0
    while i < big.size and len(idx) < smax:
        if big[i]:
            j = i
            while j < big.size and big[j]:
                j += 1
            m = i + int(np.argmax(np.abs(d[i:j])))
            idx.append(m)
            i = j
        else:
            i += 1
    out = np.zeros(len(idx), JUMP)
    if idx:
        ii = np.array(idx)
        out["t"] = np.round((ii + L) / fs * 1e9).astype(np.uint32)
        out["deg"] = np.degrees(d[ii]).astype(np.float32)
    return out


def _dbm(z: np.ndarray) -> float:
    p = float(np.mean(np.abs(z) ** 2))
    return float(10 * np.log10(p / 50.0) + 30) if p > 0 else np.nan


def _hash(wf: int, slope: float, bw: float, dur_ns: float) -> bytes:
    q = lambda v: f"{v:.3g}"
    return hashlib.sha256(f"{wf}|{q(slope)}|{q(bw)}|{q(dur_ns)}".encode()).digest()


# ------------------------------------------------------------------ extracción
def extract(sig, i0: int = 0, i1: int | None = None, cfg: CdwCfg | None = None, rf: float | None = None,
            if_: float | None = None, t0_ns: int = 0, progress=None, profile: str = "C") -> CDWSet:
    """Eventos NG-CDW de las muestras [i0, i1) de una grabación (``ContinuousSignal``).

    rf / if_: RF de sintonía y FI (Hz); por omisión, las de la grabación.
    profile: "C" mide también la fase, los saltos de fase, la ley de frecuencia y la huella.
    progress(fracción) puede devolver True para abortar (se devuelve lo extraído hasta ahí).
    """
    cfg = cfg or CdwCfg()
    fs = float(sig.fs)
    i1 = sig.n if i1 is None else min(int(i1), sig.n)
    i0 = max(0, int(i0))
    off = (sig.rf if rf is None else rf) - (sig.if_ if if_ is None else if_)
    full_c = profile.upper() == "C"
    D, rate = cfg.decim, 0.0
    if not D:
        D, rate = auto_decim(_analytic(sig.read(i0, min(i1, i0 + (1 << 21)))), fs)
    B = max(cfg.bloque, 2000 * D)
    rows: list[dict] = []
    pos = i0
    last_start = -np.inf
    burst, chirp, prev_end = 0, 0, None
    win = cfg.ventana_s or 0.0
    while pos < i1 - 8 * D and len(rows) < MAX_EVENTS:
        e = min(i1, pos + B)
        z = _analytic(sig.read(pos, e))
        tq, f, a = freq_law(z, fs, D)
        if f.size < 16:
            break
        thr = cfg.umbral_rel * float(np.percentile(a, 95))
        sel = a > thr if np.count_nonzero(a > thr) > 16 else np.ones(a.size, bool)
        fon = median_filter(f, 5)[sel]
        R = float(np.percentile(fon, 99) - np.percentile(fon, 1))                   # excursión (sin picos)
        noise = 1.48 * float(np.median(np.abs(np.diff(f[sel])))) / np.sqrt(2) + 1e-12  # ruido por punto
        has_fm = R > max(8 * noise, 2e-3 * fs)
        new_rows: list[dict] = []
        if has_fm:
            segs = _segments(tq, f, a, D, thr, R, noise, z, fs)
            wf = _waveform(segs, tq, f)
            # el primer y el último tramo están cortados por el bloque (salvo que la señal aparezca o
            # desaparezca ahí); también el primero y el último de la grabación
            keep = [s for k, s in enumerate(segs) if (k > 0 or s.edge_l) and (k < len(segs) - 1 or s.edge_r)]
            for s in keep:
                s0, s1 = int(round(s.t0)), int(round(s.t1))
                if s1 - s0 < 4 * D:
                    continue
                start = pos + s.t0
                if start <= last_start + D / 2:
                    continue
                zz = z[s0:s1]
                dur = s.t1 - s.t0
                if s.kind == "plano":
                    fst = fen = float(np.median(f[s.a:s.b]))
                    slope, bw, sdev = 0.0, 0.0, 0.0
                    fmod = np.full(zz.size, fst)
                elif s.kind == "curva":                        # extremos medidos y pendiente media
                    fst = s.f_l if np.isfinite(s.f_l) else float(np.mean(f[s.a:s.a + 2]))
                    fen = s.f_r if np.isfinite(s.f_r) else float(np.mean(f[s.b - 2:s.b]))
                    slope = (fen - fst) / dur * fs
                    bw = float(np.ptp(f[s.a:s.b]))
                    sdev = 100 * s.rel
                    fmod = np.interp(np.arange(zz.size) + s0, tq, f)
                else:
                    fst, fen = s.c, s.c + s.k * dur
                    slope = s.k * fs                            # Hz/s
                    bw = abs(fen - fst)
                    sdev = 100 * s.rel
                    if s.kind == "recta":
                        fmod = fst + s.k * np.arange(zz.size)
                    else:
                        fmod = np.interp(np.arange(zz.size) + s0, tq, f)
                row = dict(toa_ns=int(t0_ns + round(start / fs * 1e9)), dur_ns=dur / fs * 1e9,
                           f_start=(fst + off) / 1e6, f_stop=(fen + off) / 1e6, bw=bw / 1e6,
                           slope=slope / 1e12, slope_dev=sdev, waveform=wf, submod=0,
                           pa_dbm=_dbm(zz), snr_db=snr_m2m4(zz), aoa_deg=np.nan, aoa_conf=0.0,
                           _start=start, _end=pos + s.t1, _edge=s.edge_l)
                if full_c:
                    p0, pn, coh, _r = _phase(zz, fs, fmod)
                    row.update(phase0=p0, phase_noise=pn, coherence=coh)
                    if cfg.if_law_pts:
                        kk = np.linspace(s.a, s.b - 1, min(cfg.if_law_pts, s.b - s.a)).round().astype(int)
                        dt = (tq[kk[1]] - tq[kk[0]]) / fs * 1e9 if kk.size > 1 else 0.0
                        row["if_law"] = (dt, (f[kk] + off) / 1e6)
                    if wf == 4 and s.kind == "plano":
                        row["steps"] = np.array([row["f_start"]])
                new_rows.append(row)
                last_start = start
            if e >= i1:
                pos = i1
            else:                                    # el bloque siguiente empieza antes del último tramo
                cand = pos + int(segs[-1].t0) - 20 * D if segs else e - 20 * D
                pos = cand if cand > pos + B // 4 else e - 20 * D
        else:
            W = int(win * fs) if win else int(min(max(64, 1e-3 * fs), max(64, (i1 - i0) // 20)))
            W = max(64, W)
            on = a > thr
            for w0 in range(0, z.size - W + 1, W):
                zz = z[w0:w0 + W]
                q0, q1 = w0 // D, min(on.size, (w0 + W) // D)
                if q1 <= q0 or np.mean(on[q0:q1]) < 0.5:
                    continue
                start = pos + w0
                if start <= last_start + D / 2:
                    continue
                order = C.psk_order(zz, fs)
                fc = C.carrier(zz, fs, order or 1)
                sm = C.summary(zz, fs, off, 0.0, nfft=min(4096, W))
                wf = 7 if order == 2 else 8 if order > 2 else 0
                row = dict(toa_ns=int(t0_ns + round(start / fs * 1e9)), dur_ns=W / fs * 1e9,
                           f_start=(fc + off) / 1e6, f_stop=(fc + off) / 1e6, bw=sm.bw99_hz / 1e6, slope=0.0,
                           slope_dev=0.0, waveform=wf, submod=0, pa_dbm=_dbm(zz), snr_db=snr_m2m4(zz),
                           aoa_deg=np.nan, aoa_conf=0.0, _start=start, _end=start + W, _edge=False)
                if full_c:
                    p0, pn, coh, _r = _phase(zz ** (order or 1), fs, np.full(W, fc * (order or 1)))
                    row.update(phase0=p0 / (order or 1), phase_noise=pn / (order or 1), coherence=coh)
                    if order:
                        row["jumps"] = _jumps(zz, fs, fc, order, cfg.max_saltos)
                new_rows.append(row)
                last_start = start
            done = (z.size // W) * W
            pos = pos + done if done else e
            if e >= i1:
                pos = i1
        rows.extend(new_rows)
        if progress and progress((pos - i0) / max(1, i1 - i0)):
            break
    # bursts, chirp_id, BRI y fase chirp a chirp
    gap_tol = 3 * D
    for r in rows:
        if prev_end is None or r["_edge"] or r["_start"] - prev_end > max(gap_tol, 0.1 * (r["_end"] - r["_start"])):
            if prev_end is not None:
                burst += 1
            chirp = 0
        r.update(burst_id=burst, chirp_id=chirp)
        chirp += 1
        prev_end = r["_end"]
    # BRI: de un inicio de burst al siguiente, contando solo los burst cuyo inicio se ha visto (la
    # señal aparece); si no, la mediana de los demás. 0 en una señal continua (un solo burst).
    bt0, seen = {}, {}
    for r in rows:
        if r["burst_id"] not in bt0:
            bt0[r["burst_id"]], seen[r["burst_id"]] = r["toa_ns"], r["_edge"]
    d = {b: float(bt0[b + 1] - bt0[b]) for b in bt0 if b + 1 in bt0 and seen[b] and seen[b + 1]}
    d_med = float(np.median(list(d.values()))) if d else 0.0
    for r in rows:
        r["bri_ns"] = d.get(r["burst_id"], d_med)
    if full_c and rows:
        for p, r in zip([None] + rows[:-1], rows):
            if p is not None and p["burst_id"] == r["burst_id"] and "phase0" in r and "phase0" in p:
                r["c2c"] = float((r["phase0"] - p["phase0"] + 180) % 360 - 180)
        if cfg.huella:
            for b in set(r["burst_id"] for r in rows):
                grp = [r for r in rows if r["burst_id"] == b]
                ms = np.median([r["slope"] for r in grp])
                md = np.median([r["dur_ns"] for r in grp])
                for r in grp:
                    r["hash"] = _hash(r["waveform"], ms, np.median([g["bw"] for g in grp]), md)
                    dev = abs(r["slope"] - ms) / max(abs(ms), 1e-12) if ms else 0.0
                    ddev = abs(r["dur_ns"] - md) / max(md, 1e-12)
                    r["similarity"] = float(np.clip(1 - max(dev, ddev), 0, 1))
                    r["emitter_class"] = 0
                    r["anomaly"] = int(max(dev, ddev) > 0.1)
    for r in rows:
        for k in [k for k in r if k.startswith("_")]:
            del r[k]
    out = CDWSet.from_rows(rows, info={"Tipo": "NG-CDW", "D": D, "cadencia_hz": rate,
                                       "formas": ", ".join(sorted({WAVEFORMS[r["waveform"]] for r in rows}))})
    out.meta.update(signal_file=getattr(sig, "path", ""), signal_fs_hz=fs, signal_rf_hz=float(off + (if_ or 0.0)),
                    signal_if_hz=float(if_ if if_ is not None else getattr(sig, "if_", 0.0)), signal_t0_ns=int(t0_ns))
    return out


def _analytic(x: np.ndarray) -> np.ndarray:
    return x if np.iscomplexobj(x) else hilbert(x - x.mean())


# ------------------------------------------------------------------ comparación
@dataclass
class CdwMatch:
    n_ref: int
    n_med: int
    emparejados: int
    err_toa_ns: float          # mediana del error absoluto
    err_dur_pct: float
    err_f_mhz: float           # frecuencia inicial y final
    err_slope_pct: float
    forma_ok: float            # fracción con la misma forma de onda

    def text(self) -> str:
        return (f"{self.emparejados} de {self.n_ref} eventos de la referencia emparejados ({self.n_med} medidos) · "
                f"error mediano: TOA {self.err_toa_ns:.1f} ns, duración {self.err_dur_pct:.2f} %, "
                f"frecuencias {self.err_f_mhz * 1e3:.2f} kHz, pendiente {self.err_slope_pct:.2f} % · "
                f"forma de onda correcta en el {100 * self.forma_ok:.0f} %")


def compare(med: CDWSet, ref: CDWSet) -> CdwMatch:
    """Empareja cada evento de la referencia (la verdad del simulador) con el medido más cercano
    en TOA (dentro de un cuarto de su duración) y resume los errores."""
    tm, tr = med.data["toa_ns"].astype(float), ref.data["toa_ns"].astype(float)
    if tm.size == 0 or tr.size == 0:
        return CdwMatch(tr.size, tm.size, 0, *([np.nan] * 4), 0.0)
    k = np.clip(np.searchsorted(tm, tr), 1, tm.size - 1)
    k = np.where(np.abs(tm[k - 1] - tr) < np.abs(tm[k] - tr), k - 1, k)
    ok = np.abs(tm[k] - tr) < 0.25 * np.maximum(ref.data["dur_ns"], 1)
    if not ok.any():
        return CdwMatch(tr.size, tm.size, 0, *([np.nan] * 4), 0.0)
    m, r = med.data, ref.data
    km, kr = k[ok], np.nonzero(ok)[0]
    med_ = lambda v: float(np.nanmedian(v)) if np.size(v) else np.nan
    with np.errstate(divide="ignore", invalid="ignore"):
        e_s = np.abs(m["slope"][km] - r["slope"][kr]) / np.abs(r["slope"][kr]) * 100
    e_s = e_s[np.isfinite(e_s)]
    return CdwMatch(tr.size, tm.size, int(ok.sum()), med_(np.abs(tm[km] - tr[kr])),
                    med_(np.abs(m["dur_ns"][km] - r["dur_ns"][kr]) / np.maximum(r["dur_ns"][kr], 1) * 100),
                    med_(np.concatenate([np.abs(m["f_start"][km] - r["f_start"][kr]),
                                         np.abs(m["f_stop"][km] - r["f_stop"][kr])])),
                    med_(e_s) if e_s.size else 0.0, float(np.mean(m["waveform"][km] == r["waveform"][kr])))
