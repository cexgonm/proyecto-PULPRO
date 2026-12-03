"""Análisis intrapulso (carpeta intra/ de SITRADISER: appintra, ana_intra.m y auxiliares).

A partir de las muestras complejas de un pulso (I − jQ) se obtiene:

* frecuencia instantánea sin filtrar (``pscfd`` con P = 3) y filtrada
  (estimador de Kay de ventana centrada, ``pscfd`` con P < 0);
* modulación de frecuencia por la forma de la frecuencia en 3 tramos (det_modf);
* fase recuperada con un PLL al cuadrado (BPSK), umbralizada a 0/π (pll_fase,
  umb_fase), modulación de fase (det_modp) y código Barker (det_barker);
* clasificación final y código TTC (ana_intra.m, ttc2txt.m).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.signal import lfilter, resample_poly
from scipy.signal.windows import triang

from pulpro.analysis.dsp import filtmed, margdat

# ------------------------------------------------------------------- utilidades


def fir_pscfd(P: int) -> np.ndarray:
    P = int(np.floor(P))
    Q = (P - 1) // 2
    Ni = (P + 3) / 2
    p = np.arange(0, Q + 1)
    v = 3 * Ni / (2 * (Ni ** 2 - 1)) * (1 - (p / Ni) ** 2)
    h = np.zeros(2 * Q + 1)
    h[Q + p] = v
    h[Q - p] = v
    return h


def _ang(z: np.ndarray, f0: int) -> np.ndarray:
    if f0 > 0:
        return np.mod(np.angle(z) + 2 * np.pi, 2 * np.pi) / (2 * np.pi)
    return np.mod(np.angle(z) + np.pi, 2 * np.pi) / (2 * np.pi) - 0.5


def pscfd(x: np.ndarray, P: int = 45, f0: int = 1) -> np.ndarray:
    """Frecuencia instantánea normalizada (ciclos/muestra) por diferencia de fase suavizada (pscfd.m).

    P > 0: filtro causal de P coeficientes; P < 0: ventana centrada de |P| muestras.
    """
    x = np.asarray(x).ravel()
    N = x.size
    if N <= 1:
        return np.full(N, np.nan)
    if np.iscomplexobj(x) and np.any(np.imag(x)):
        z = x
    else:
        from scipy.signal import hilbert
        z = hilbert(np.real(x))
    fi = np.zeros(N)
    w = z[1:] * np.conj(z[:-1])
    if P > 0:
        fi[:-1] = _ang(lfilter(fir_pscfd(P), 1, w), f0)
        fi[-1] = fi[-2]
        return fi
    m = min(int(np.floor(abs(P) / 2)), N // 2)
    if m < 1:
        fi[:-1] = _ang(w, f0)
        fi[-1] = fi[-2]
        return fi
    v = 2 * m + 1
    h = fir_pscfd(v)
    # tramo central (índices 1-based m+1 … N-m-1)
    if N - m - 1 >= m + 1:
        mid = np.convolve(w, h[::-1], mode="valid")            # sum(h·w(i-m:i+m))
        fi[m:N - m - 1] = _ang(mid[:N - 2 * m - 1], f0)
    start = 3 if f0 > 0 else 2
    for i in range(start, m + 1):                               # bordes iniciales
        vv = 2 * i - 1
        fi[i - 1] = _ang(np.sum(fir_pscfd(vv) * w[:vv]), f0)
    last = N - 1 if f0 > 0 else N - 2
    for i in range(N - m, last + 1):                            # bordes finales
        vv = 2 * (N - 1 - i) + 1
        if vv < 1:
            continue
        fi[i - 1] = _ang(np.sum(fir_pscfd(vv) * w[2 * i - N:N - 1]), f0)
    if N >= 3:
        fi[0:2] = fi[2]
        fi[-2:] = fi[-3]
    return fi


def lms_tono(s: np.ndarray, f0: float, BW: float, mu: float) -> np.ndarray:
    """Filtro LMS que sigue un tono de frecuencia f0 (lms_tono.m, M = 1)."""
    s = np.asarray(s, dtype=complex).ravel()
    N = s.size
    x1 = np.sqrt(np.pi * BW / mu) * np.exp(2j * np.pi * f0 * np.arange(1, N + 1))
    y = np.zeros(N, dtype=complex)
    w = 0j
    for i in range(1, N - 1):
        e = s[i] - y[i - 1]
        w = w + 2 * mu * e * np.conj(x1[i - 1])
        y[i] = w * x1[i]
    return y


def filtlattice(x: np.ndarray, fc: float, bw: float) -> np.ndarray:
    """Filtro paso banda en celosía centrado en fc (filtlattice.m)."""
    k1 = -np.cos(2 * np.pi * fc)
    k2 = (1 - np.tan(bw / 2)) / (1 + np.tan(bw / 2))
    B = [k2, k1 * (1 + k2), 1]
    A = [1, k1 * (1 + k2), k2]
    return (x - lfilter(B, A, x)) * 0.5


def pll(x: np.ndarray, f0: float, N: float = 2, ca: float = 0.707, ts: float = 100) -> np.ndarray:
    """PLL de segundo orden; devuelve la portadora recuperada elevada a N (pll.m)."""
    wn = 4 / (ts * ca)
    g1 = 1 - np.exp(-2 * ca * wn)
    g2 = 1 + np.exp(-2 * ca * wn) - 2 * np.exp(-ca * wn) * np.cos(wn * np.sqrt(1 - ca ** 2))
    b0, b1, b2 = 0.0, g1 + g2, -g1
    a1, a2 = -2.0, 1.0
    y, z0, z1 = 0.0, 0.0, 0.0
    out = np.zeros(x.size, dtype=complex)
    for n in range(1, x.size + 1):
        ph = 2 * np.pi * f0 * n + y
        out[n - 1] = np.exp(1j * ph * N)
        xs = x[n - 1] * np.exp(-1j * ph)
        e = np.arctan2(xs.imag, xs.real)
        y = b0 * e + z0
        z0 = b1 * e + z1 - a1 * y
        z1 = b2 * e - a2 * y
    return out


def pll_fase(s: np.ndarray, N: int = 2, fp: float | None = None, bw: float = 0.05) -> np.ndarray:
    """Fase del pulso respecto a la portadora recuperada (pll_fase.m).

    Corrección respecto al original: pll_fase.m calculaba el desplazamiento de
    la fase dominante pero devolvía la fase sin corregir; aquí se resta, para
    que los saltos 0/π queden lejos del umbral de umb_fase.
    """
    s = np.asarray(s, dtype=complex).ravel()
    if fp is None:
        S = np.abs(np.fft.fft(s - s.mean(), 1024))
        fp = np.fft.fftfreq(1024)[int(np.argmax(S))]
    sp = filtlattice(s ** N, N * fp, bw)
    sp = pll(sp, N * fp, 1 / N)
    fase = np.angle(s * np.conj(sp))
    h, edges = np.histogram(fase, bins=np.linspace(-np.pi - np.pi / 50, np.pi + np.pi / 50, 52))
    centres = (edges[:-1] + edges[1:]) / 2
    off = centres[int(np.argmax(h))]
    return np.angle(np.exp(1j * (fase - off)))


def umb_fase(fase: np.ndarray, N: int = 2, Vf: int = 5) -> tuple[np.ndarray, int]:
    """Cuantifica la fase a N niveles y filtra con mediana (umb_fase.m)."""
    f = np.mod(fase + np.pi / N + 2 * np.pi, 2 * np.pi)
    q = np.zeros(f.size)
    for n in range(1, N):
        k = (f >= (n - 1) * 2 * np.pi / N) & (f < n * 2 * np.pi / N)
        q[k] = 2 * np.pi / N * n
    Vf += 1 if Vf % 2 == 0 else 0
    q = filtmed(q, Vf)
    if q.size > Vf:
        q[:Vf // 2] = q[(Vf + 1) // 2 - 1]
    return q, int(np.count_nonzero(np.diff(q) > 0))


def det_modf(f: np.ndarray, R: float) -> int:
    """Tipo de modulación de frecuencia por la mediana de 3 tramos (det_modf.m)."""
    Lf = f.size
    if Lf < 8:
        return 0

    def med(a, b):
        a, b = int(np.ceil(a)), int(np.floor(b))
        seg = f[max(a, 1) - 1:max(b, a)]
        return float(np.median(seg)) if seg.size else float(np.median(f))

    A = med(Lf / 8, Lf / 8 + Lf / 8)
    B = med(3 * Lf / 8, 3 * Lf / 8 + Lf / 4)
    C = med(6 * Lf / 8, 6 * Lf / 8 + Lf / 8)
    if abs(A - B) < R / 2 and abs(B - C) < R / 2 and abs(A - C) < R:
        return 0
    if (B - A) > R / 2 and (C - B) > R / 2 and (C - A) > R:
        return 1
    if (A - B) > R / 2 and (B - C) > R / 2 and (A - C) > R:
        return 2
    if (B - A) > R and (B - C) > R:
        return 3
    if (A - B) > R and (C - B) > R:
        return 4
    if (B - A) > R and abs(B - C) < R / 2:
        return 5
    if abs(A - B) < R / 2 and (C - B) > R:
        return 6
    if abs(A - B) < R / 2 and (B - C) > R:
        return 7
    if (A - B) > R and abs(B - C) < R / 2:
        return 8
    return -1


def _trim(x: np.ndarray) -> np.ndarray:
    L = x.size
    return x[max(int(np.ceil(0.01 * L)), 1) - 1:int(np.floor(0.99 * L))]


def est_fp(f: np.ndarray) -> float:
    f = _trim(f)
    _, _, n = margdat(f, 0, (10, 90))
    return float(np.mean(f[n])) if n.size else float(np.mean(f))


def det_modp(fase: np.ndarray, frec: np.ndarray, R: float) -> int:
    """Modulación de fase (det_modp.m): 1 = sí, 0 = no, −1 = demasiados saltos, −3 = frecuencia plana."""
    fr = _trim(frec)
    fp = est_fp(frec)
    if np.max(np.abs(fr - fp)) < R:
        return -3
    fa = _trim(fase)
    porc_pi = np.sum(fa) / np.pi / max(fa.size, 1)
    if porc_pi > 0.9 or porc_pi <= 0.1:
        return 0
    if np.count_nonzero(np.diff(fa) > 0) > 50:
        return -1
    return 1


BARKER_1 = {2: [1, 0], 3: [1, 1, 0], 4: [1, 1, 1, 0], 5: [1, 1, 1, 0, 1], 7: [1, 1, 1, 0, 0, 1, 0],
            11: [1, 1, 1, 0, 0, 0, 1, 0, 0, 1, 0], 13: [1, 1, 1, 1, 1, 0, 0, 1, 1, 0, 1, 0, 1]}
BARKER_2 = {2: [0, 1], 3: [0, 1, 1], 4: [0, 1, 1, 1], 5: [1, 0, 1, 1, 1], 7: [0, 1, 0, 0, 1, 1, 1],
            11: [0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 1], 13: [1, 0, 1, 0, 1, 1, 0, 0, 1, 1, 1, 1, 1]}


def _normaliza(x):
    y = x - np.min(x)
    mx = np.max(y)
    return y / mx * 2 - 1 if mx > 0 else y - 1


def det_barker(fase: np.ndarray, P: float = 0.85) -> tuple[int, float]:
    """Código Barker por correlación con las secuencias de 2…13 chips (det_barker.m). 0 = pseudoaleatorio."""
    fp = _normaliza(np.asarray(fase, dtype=float))
    L = fp.size
    if L == 0:
        return 0, 0.0
    best, best_n = 0.0, 0
    for n in (2, 3, 4, 5, 7, 11, 13):
        m = 0.0
        for tab in (BARKER_1, BARKER_2):
            fb = _normaliza(np.pi * np.array(tab[n], float))
            fc = fb[np.ceil(n * np.arange(1, L + 1) / L).astype(int) - 1]
            m = max(m, float(np.max(np.abs(np.correlate(fc, fp, "full")))) / L)
        if m > best:
            best, best_n = m, n
    return (best_n if best >= P else 0), best


TTC_TEXT = {0: "Espúreo", 10: "Sin modular", 20: "Pseudoaleatoria", 21: "Barker 2", 22: "Barker 3",
            23: "Barker 4", 24: "Barker 5", 25: "Barker 7", 26: "Barker 11", 27: "Barker 13",
            30: "Frec /", 31: "Frec \\", 32: "Frec /\\", 33: "Frec \\/", 34: "Frec /‾", 35: "Frec ‾/",
            36: "Frec ‾\\", 37: "Frec \\_", 40: "Frec no lineal", -1: "¿?"}
_PHASE_TTC = {0: 20, 2: 21, 3: 22, 4: 23, 5: 24, 7: 25, 11: 26, 13: 27}
_FREQ_TTC = {1: 30, 2: 31, 3: 32, 4: 33, 5: 34, 6: 35, 7: 36, 8: 37, -1: 40}


def ttc_text(code: int) -> str:
    return f"({code:02d}) {TTC_TEXT.get(code, '¿?')}" if code >= 0 else "¿?"


@dataclass
class IntraResult:
    mod: int                 # -1 espúreo, 0 CW, 1 fase, 2 frecuencia, 3 desconocida
    tmod: int
    ttc: int                 # código TTC (10, 2x, 3x, 40...)
    f_med: float
    f_max: float
    f_min: float
    ancho: float             # µs
    F: np.ndarray = field(repr=False, default=None)      # frecuencia instantánea (MHz)
    Ff: np.ndarray = field(repr=False, default=None)     # filtrada
    fase: np.ndarray = field(repr=False, default=None)   # 0 / π
    s: np.ndarray = field(repr=False, default=None)      # señal analizada
    Fm: float = 0.0
    barker_corr: float = 0.0

    @property
    def texto(self) -> str:
        return ttc_text(self.ttc)


def ana_intra(s: np.ndarray, Fm: float, long_filt: float = 0.5, filt_pulso: bool = False,
              min_ancho: float = 0.05, res_modf: float = 2.0, res_modp: float = 0.0) -> IntraResult:
    """Análisis intrapulso completo (ana_intra.m). ``long_filt`` en µs; resoluciones en MHz."""
    s = np.asarray(s, dtype=complex).ravel()
    if filt_pulso:
        L = int(round(long_filt * Fm))
        L += 1 if L % 2 == 0 else 0
        F0 = float(np.mean(pscfd(s, L, 0)))
        s = lms_tono(s, F0, 0.05, 0.01)
        env = np.abs(s)
        nz = env > 0
        s[nz] = s[nz] / env[nz]
    F = pscfd(s, 3, 0) * Fm
    if F.size > 4:
        F[:3] = F[3]
        F[-4:] = F[-5]
    Lv = max(int(round(long_filt * Fm)), 3)
    Lv += 1 if Lv % 2 == 0 else 0
    if s.size < Lv:
        Ff = F.copy()
    else:
        Ff = pscfd(s, -Lv, 0) * Fm
        if F.size > 4:
            Ff[:3] = Ff[3]
            Ff[-4:] = Ff[-5]
    corr = 0.0
    long_enough = s.size > Fm * min_ancho
    if long_enough:
        mod_f = det_modf(Ff, res_modf)
        fp = est_fp(Ff)
        fase = pll_fase(s, 2, fp / Fm, 0.01)
        fase, _ = umb_fase(fase, 2)
        mod_p = det_modp(fase, F, res_modp)
        tb, corr = det_barker(fase)
        med = float(np.median(Ff))
        mx, mn, _ = margdat(Ff, 0, (2, 98))
        if mod_f == 0 and mod_p == 0:
            mod, tmod, fmed, fmax, fmin = 0, 0, med, med, med
        elif mod_f == 0 and mod_p == 1 and tb >= 0:
            mod, tmod, fmed, fmax, fmin = 1, tb, med, med, med
        elif mod_f > 0 and mod_p < 0:
            mod, tmod, fmed, fmax, fmin = 2, mod_f, float(np.mean(Ff)), mx, mn
        elif mod_p == 1 and tb > 0:
            mod, tmod, fmed, fmax, fmin = 1, tb, med, med, med
        elif mod_f > 0:
            mod, tmod, fmed, fmax, fmin = 2, mod_f, float(np.mean(Ff)), mx, mn
        else:
            mx, mn, _ = margdat(Ff, 0, (2, 98))
            mod, tmod, fmed, fmax, fmin = 3, 26, float(np.mean(Ff)), mx, mn
    else:
        fase = np.zeros(s.size)
        med = float(np.median(Ff)) if Ff.size else 0.0
        mod, tmod, fmed, fmax, fmin = -1, -1, med, med, med
    if mod == -1:
        ttc = 0
    elif mod == 0:
        ttc = 10
    elif mod == 1:
        ttc = _PHASE_TTC.get(tmod, -1)
    elif mod == 2:
        ttc = _FREQ_TTC.get(tmod, -1)
    else:
        ttc = -1
    return IntraResult(mod, tmod, ttc, fmed, fmax, fmin, s.size / Fm, F, Ff, fase, s, Fm, corr)


def cond_pulso(s: np.ndarray, R: int) -> tuple[np.ndarray, float]:
    """Quita el desplazamiento de frecuencia y diezma por R (cond_pulso.m). fps en ciclos/muestra."""
    s = np.asarray(s, dtype=complex).ravel()
    a, b = s[:-1], s[1:]
    den = np.abs(a) * np.abs(b)
    den[den == 0] = 1
    Fs = np.angle(np.conj(a) * b / den) / (2 * np.pi)
    _, _, n = margdat(Fs, 0, (10, 90))
    fps = float(np.mean(Fs[n])) if n.size else 0.0
    if abs(fps) > 0.05 / R:
        s = s * np.exp(-2j * np.pi * fps * np.arange(1, s.size + 1))
    else:
        fps = 0.0
    return s[::R], fps


def filttri(x: np.ndarray, N: int) -> np.ndarray:
    """Filtro triangular con ventanas reducidas en los bordes (filttri.m)."""
    x = np.asarray(x, dtype=float).ravel()
    L = x.size
    if L < N:
        return x.copy()
    m = N // 2
    y = np.zeros(L)
    h = triang(N)
    h /= h.sum()
    y[m:L - m] = np.convolve(x, h[::-1], mode="valid")[:L - 2 * m]
    for i in range(m):
        hh = triang(2 * i + 1)
        y[i] = np.sum(x[:2 * i + 1] * hh / hh.sum())
        j = L - 1 - i
        hh = triang(2 * (L - 1 - j) + 1)
        y[j] = np.sum(x[j - (L - 1 - j):] * hh / hh.sum())
    return y


def psd_pulso(s: np.ndarray, Fm: float, NFFT: int = 1024, L: float = 0.01, min_ancho: float = 0.5):
    """Espectro del pulso y de su cuadrado, suavizados y normalizados (psd_pulso.m)."""
    s = np.asarray(s, dtype=complex).ravel()
    NFFT = max(NFFT, int(2 ** np.ceil(np.log2(max(s.size, 2)))))
    Lw = int(np.floor(L * NFFT))
    Lw += 1 if Lw % 2 == 0 else 0
    M = int(np.ceil(Lw * 0.1))
    M += 1 if M % 2 == 0 else 0

    def smooth(S):
        S = filttri(filtmed(S, M), Lw)
        S = S - S.min()
        return S / S.max() if S.max() > 0 else S

    S = np.fft.fftshift(np.abs(np.fft.fft(s, NFFT)))
    f = np.arange(NFFT) * Fm / NFFT - Fm / 2
    Se = smooth(S)
    if s.size < min_ancho * Fm:
        S2e = np.zeros_like(Se)
    else:
        s2 = resample_poly(s, 2, 1) ** 2
        S2 = np.fft.fftshift(np.abs(np.fft.fft(s2, 2 * NFFT)))[0::2]
        S2e = smooth(S2)
    return Se, S2e, f


def xcorr_intra(iq: np.ndarray) -> np.ndarray:
    """Autocorrelación normalizada del pulso (xcorr_intra.m)."""
    iq = np.asarray(iq, dtype=complex).ravel()
    x = np.correlate(iq, iq, "full")
    c = np.abs(x[(x.size - 1) // 2])
    return x / c if c else x
