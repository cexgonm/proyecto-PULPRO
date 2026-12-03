"""Análisis de onda continua: port de SITRADISER/continuo/appcontinuo.m.

Operaciones sobre un tramo de la grabación (como los botones de appcontinuo):

* ``spectrum``: densidad espectral (Welch) con el eje en RF (RF − FI + f).
* ``band``: filtro paso banda FIR de 127 coeficientes centrado en ``fc`` con ancho ``bw`` y,
  opcionalmente, diezmado.
* ``inst_amplitude``: amplitud instantánea |x + j·H(x)| suavizada (modulación AM, scan).
* ``inst_frequency``: frecuencia instantánea en RF (pscfd), FM, FMCW, saltos.
* ``inst_phase``: fase instantánea respecto a la portadora recuperada, con no linealidad de
  orden N (1 portadora pura, 2 BPSK, 4 QPSK).
* ``trunking``: seguimiento de un tono con filtro LMS (lms_tono).
* ``modulation_spectrum``: espectro de cualquiera de las magnitudes instantáneas; su pico da
  la cadencia de la modulación (frecuencia de la moduladora, del barrido FMCW…).

Mejoras de PULPRO, señaladas en el código:

* Señal analítica con la transformada de Hilbert exacta (FFT) en lugar del FIR de 33
  coeficientes (thilbert), que deformaba los bordes y las frecuencias bajas.
* Diezmado a banda base compleja (el original devolvía la parte real a Fm/N, lo que pliega
  el espectro); la frecuencia de muestreo resultante cubre el ancho pedido.
* Fase: la portadora se recupera elevando la señal a la potencia N y tomando el pico de su
  espectro, más un seguimiento lento de la fase residual (estimador de Viterbi y Viterbi), en
  vez del PLL sobre la señal remuestreada ×N, que necesitaba la frecuencia exacta del cursor.
* ``summary``: parámetros automáticos (portadora, anchos de banda −3 dB, −20 dB y 99 %,
  profundidad AM, desviación y cadencia FM) y un tipo orientativo.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import uniform_filter1d
from scipy.signal import firwin, hilbert, lfilter, welch

from pulpro.analysis.intra import lms_tono, pscfd


def analytic(x: np.ndarray) -> np.ndarray:
    return x if np.iscomplexobj(x) else hilbert(x - x.mean())


def spectrum(x: np.ndarray, fs: float, nfft: int = 1024, f_off: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(frecuencia en Hz desplazada ``f_off``, densidad en dB). En compleja, de −fs/2 a fs/2."""
    nper = int(min(max(16, nfft), x.size))
    if np.iscomplexobj(x):
        f, S = welch(x, fs, nperseg=nper, return_onesided=False, detrend=False)
        o = np.argsort(f)
        f, S = f[o], S[o]
    else:
        f, S = welch(x, fs, nperseg=nper, detrend=False)
    return f + f_off, 10 * np.log10(np.maximum(S, 1e-300))


def band(x: np.ndarray, fs: float, fc: float, bw: float, decimate: bool = False, ntaps: int = 127):
    """Filtro paso banda en [fc − bw/2, fc + bw/2] (frecuencias de la señal digital).

    Sin diezmado devuelve (señal filtrada, fs, 0). Con diezmado, la banda pasa a 0 Hz en
    compleja: devuelve (señal compleja, fs/N, fc) con fc la frecuencia que ahora está en 0.
    """
    if not decimate:
        lo, hi = fc - bw / 2, fc + bw / 2
        if np.iscomplexobj(x):
            h = firwin(ntaps, bw / 2, fs=fs) * np.exp(2j * np.pi * fc * (np.arange(ntaps) - ntaps // 2) / fs)
        elif lo / (fs / 2) < 0.001:
            h = firwin(ntaps, min(hi, fs / 2 * 0.999), fs=fs)
        else:
            h = firwin(ntaps, [lo, min(hi, fs / 2 * 0.999)], pass_zero=False, fs=fs)
        y = lfilter(h, 1, x)
        return np.concatenate([y[ntaps // 2:], np.zeros(ntaps // 2, y.dtype)]), fs, 0.0
    z = analytic(x) * np.exp(-2j * np.pi * fc * np.arange(x.size) / fs)
    h = firwin(ntaps, bw / 2, fs=fs)
    z = lfilter(h, 1, z)
    z = np.concatenate([z[ntaps // 2:], np.zeros(ntaps // 2, complex)])
    N = max(1, int(np.floor(fs / (1.25 * bw))))
    return z[::N], fs / N, fc


def inst_amplitude(x: np.ndarray, smooth: int = 1) -> np.ndarray:
    a = np.abs(analytic(x))
    return uniform_filter1d(a, smooth) if smooth > 1 else a


def inst_frequency(x: np.ndarray, fs: float, L: int = 9) -> np.ndarray:
    """Frecuencia instantánea en Hz de la señal digital (pscfd con filtro de L coeficientes)."""
    L = max(3, L | 1)
    f = pscfd(analytic(x), L, 1)
    if np.iscomplexobj(x):
        f = np.mod(f + 0.5, 1.0) - 0.5                         # pscfd da 0…1 ciclos/muestra: centrar en ±0,5
    return f * fs


def carrier(x: np.ndarray, fs: float, order: int = 1) -> float:
    """Frecuencia de la portadora (Hz de la señal digital) elevando a la potencia ``order``."""
    z = analytic(x) ** order
    nfft = 1 << int(np.ceil(np.log2(max(z.size, 256))))
    S = np.abs(np.fft.fft(z * np.hanning(z.size), nfft))
    f = np.fft.fftfreq(nfft, 1 / fs)
    k = int(np.argmax(S))
    if 0 < k < nfft - 1:                                       # interpolación parabólica
        a, b, c = np.log(S[k - 1] + 1e-300), np.log(S[k] + 1e-300), np.log(S[(k + 1) % nfft] + 1e-300)
        d = 0.5 * (a - c) / (a - 2 * b + c) if (a - 2 * b + c) != 0 else 0.0
        return float((f[k] + d * fs / nfft) / order)
    return float(f[k] / order)


def inst_phase(x: np.ndarray, fs: float, order: int = 1, fc: float | None = None, track: int = 0) -> np.ndarray:
    """Fase instantánea (grados, 0–360) respecto a la portadora recuperada.

    order: 1 portadora pura o AM/FM, 2 BPSK, 4 QPSK. track: muestras de la ventana de seguimiento
    de la fase residual (0 = 1 % del tramo, al menos 64).
    """
    z = analytic(x)
    fc = carrier(z, fs, order) if fc is None else fc
    n = np.arange(z.size)
    b = z * np.exp(-2j * np.pi * fc * n / fs)
    W = track or max(64, z.size // 100)
    zn = b ** order
    ph = np.angle(uniform_filter1d(zn.real, W) + 1j * uniform_filter1d(zn.imag, W))
    ph = np.unwrap(ph) / order                                 # fase de la portadora (deriva lenta)
    return np.mod(np.degrees(np.angle(b * np.exp(-1j * ph))), 360.0)


def trunking(x: np.ndarray, fs: float, f0: float, bw: float = 0.05, mu: float = 0.001) -> np.ndarray:
    """Tono de frecuencia f0 (Hz de la señal digital) seguido con un filtro LMS (lms_tono)."""
    return np.real(lms_tono(analytic(x), f0 / fs, bw, mu))


def modulation_spectrum(v: np.ndarray, fs: float, nfft: int = 4096):
    """Espectro de una magnitud instantánea (sin continua) y frecuencia de su pico (Hz)."""
    v = np.asarray(v, float)
    nper = int(min(v.size, max(nfft, 1 << int(np.log2(max(v.size // 4, 2))))))   # resolución fina
    f, S = spectrum(v - np.mean(v), fs, nper)
    m = f > fs / max(nper, 1) * 2                              # sin la componente casi continua
    k = int(np.argmax(np.where(m, S, -np.inf)))
    fk = float(f[k])
    if 0 < k < f.size - 1:                                     # interpolación parabólica del pico
        a, b, c = S[k - 1], S[k], S[k + 1]
        den = a - 2 * b + c
        if den != 0:
            fk += 0.5 * (a - c) / den * (f[1] - f[0])
    return f, S, fk


def psk_order(x: np.ndarray, fs: float) -> int:
    """Orden de PSK (2 BPSK, 4 QPSK) si al elevar a la potencia N aparece una línea espectral que no
    está en la señal original; 0 si no."""
    z = analytic(x)
    n = min(z.size, 1 << 16)
    z = z[:n]

    def line(m):
        S = np.abs(np.fft.fft(z ** m * np.hanning(n))) ** 2
        k = int(np.argmax(S))
        return float(S[[k - 1, k, (k + 1) % n]].sum() / (S.sum() + 1e-300))   # energía en la línea

    # Fracción de la energía en la línea más fuerte (antes, pico / mediana del espectro, que
    # fallaba con señales sobremuestreadas: su espectro ocupa poca banda y la mediana es el ruido)
    l1 = line(1)
    for m in (2, 4):
        lm = line(m)
        if lm > 0.15 and lm > 4 * l1:
            return m
    return 0


@dataclass
class CwSummary:
    portadora_hz: float                  # centroide de la banda ocupada (en FM no es el pico)
    bw3_hz: float
    bw20_hz: float
    bw99_hz: float
    am_profundidad: float
    fm_desviacion_hz: float
    cadencia_hz: float
    tipo: str


def _bw(f, S_db, drop):
    k = int(np.argmax(S_db))
    thr = S_db[k] - drop
    lo = k
    while lo > 0 and S_db[lo - 1] >= thr:
        lo -= 1
    hi = k
    while hi < S_db.size - 1 and S_db[hi + 1] >= thr:
        hi += 1
    return float(f[hi] - f[lo])


def summary(x: np.ndarray, fs: float, rf: float = 0.0, if_: float = 0.0, nfft: int = 4096) -> CwSummary:
    """Parámetros automáticos de un tramo de onda continua (orientativos)."""
    f, S = spectrum(x, fs, nfft, rf - if_)
    P = 10 ** (S / 10)
    c = np.cumsum(P) / P.sum()
    i0, i1 = np.searchsorted(c, 0.005), np.searchsorted(c, 0.995)
    bw99 = float(f[i1] - f[i0])
    centre = float(np.sum(f[i0:i1 + 1] * P[i0:i1 + 1]) / np.sum(P[i0:i1 + 1]))   # centroide de la banda
    a = inst_amplitude(x, 9)
    lo, hi = np.percentile(a, [2, 98])
    depth = float((hi - lo) / (hi + lo)) if hi + lo > 0 else 0.0
    fi = inst_frequency(x, fs, 15)
    flo, fhi = np.percentile(fi, [2, 98])
    dev = float((fhi - flo) / 2)
    psk = psk_order(x, fs)
    if psk:
        rate, tipo = 0.0, f"PSK de {psk} fases" if psk > 2 else "BPSK"
    elif dev > 3 * bw99 / 8 and dev > 0.02 * fs:
        _, _, rate = modulation_spectrum(fi, fs, nfft)
        tipo = "FM / FMCW"
    elif depth > 0.15:
        _, _, rate = modulation_spectrum(a, fs, nfft)
        tipo = "AM"
    else:
        rate = 0.0
        tipo = "Sin modulación apreciable (tono)" if bw99 < 0.05 * fs else "Banda ancha / ruido"
    return CwSummary(centre, _bw(f, S, 3), _bw(f, S, 20), bw99, depth, dev, rate, tipo)
