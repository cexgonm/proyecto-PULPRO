"""Periodo y tipo de scan de antena por varias técnicas (ampliación de PULPRO sobre SITRADISER).

Técnicas de periodo (ARP, antenna rotation/scan period) sobre la amplitud de los pulsos de UN emisor:

* **SITRADISER** (``scan.res_scn``): histograma de intervalos entre máximos de haz.
* **Autocorrelación (Barshan & Eravci)**: B. Barshan, B. Eravci, «Automatic radar antenna scan type
  recognition in electronic warfare», IEEE Trans. AES 48(4):2908-2931, 2012. La PA normalizada se
  remuestrea uniformemente (ceros donde no se detectan pulsos) y el periodo es el primer máximo de la
  autocorrelación normalizada (ventana W = N/3) que supera un umbral (0,98 simulado; 0,85 en datos
  reales según el artículo).
* **Periodograma con suma de armónicos (HPS)**: |FFT|² de la misma secuencia; la fundamental es la
  frecuencia que maximiza la suma de sus 5 primeros armónicos (un haz estrecho tiene muchos armónicos
  y el pico más alto del espectro no suele ser la fundamental).

Clasificación del tipo de scan (artículo de Barshan & Eravci): sobre un periodo promediado de M
muestras se calculan 4 rasgos — kurtosis, nº de lóbulos principales (correlación cruzada con el lóbulo
mayor ≥ 0,95), variación de amplitud entre lóbulos y relación máx/mín de tiempos entre lóbulos — y se
aplica una regla tipo árbol de decisión (el artículo entrena el árbol con datos simulados; aquí los
umbrales son fijos y ajustables).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy import stats
from scipy.signal import fftconvolve, find_peaks

SCAN_TYPES_AE = ("CIRCULAR", "SECTORIAL", "RASTER", "HELICOIDAL", "CÓNICO", "SIN SCAN / SEGUIMIENTO", "DESCONOCIDO")


@dataclass
class PeriodEstimate:
    method: str
    period: float | None            # s
    score: float = 0.0
    curve_x: np.ndarray = field(default_factory=lambda: np.empty(0))   # s (lags) o Hz
    curve_y: np.ndarray = field(default_factory=lambda: np.empty(0))
    note: str = ""

    @property
    def rate_hz(self):
        return 1.0 / self.period if self.period else None

    @property
    def rpm(self):
        return 60.0 / self.period if self.period else None


@dataclass
class ScanTypeResult:
    tipo: str
    kurtosis: float
    n_beams: int
    amp_var: float
    time_ratio: float
    beam_positions: np.ndarray       # s dentro del periodo
    beamwidth_s: float | None
    beamwidth_deg: float | None
    profile_t: np.ndarray            # s
    profile: np.ndarray              # periodo promediado (0..1)
    periods_averaged: int


def resample(toa_us: np.ndarray, pa: np.ndarray, ts: float | None = None, max_samples: int = 400_000,
             min_ts: float = 0.0, smooth: int = 1):
    """PA normalizada en una rejilla uniforme de paso ts (s); máximo por celda, ceros sin pulsos.

    ``min_ts`` y ``smooth`` (máximo móvil de ``smooth`` celdas) dan una envolvente más estable cuando el
    haz es estrecho y hay pocos pulsos por lóbulo.
    """
    t = (np.asarray(toa_us, float) - float(np.min(toa_us))) / 1e6
    a = np.asarray(pa, float)
    ok = np.isfinite(t) & np.isfinite(a)
    t, a = t[ok], np.clip(a[ok], 0, None)
    dur = float(t.max()) if t.size else 0.0
    if ts is None:
        d = np.diff(np.sort(t))
        ts = float(np.median(d[d > 0])) if np.any(d > 0) else 1e-3
    ts = max(ts, dur / max_samples, min_ts, 1e-6)
    n = int(dur / ts) + 1
    x = np.zeros(n)
    np.maximum.at(x, np.minimum((t / ts).astype(int), n - 1), a)
    if smooth > 1:
        from scipy.ndimage import maximum_filter1d
        x = maximum_filter1d(x, smooth)
    if x.max() > 0:
        x /= x.max()
    return x, ts


def norm_autocorr(x: np.ndarray, max_lag: int, W: int | None = None) -> np.ndarray:
    """r[l] = Σ x[n]x[n+l] / sqrt(Σ x[n]² · Σ x[n+l]²), n = 0..W−1 (ec. (2) de Barshan & Eravci)."""
    N = x.size
    W = W or N // 3
    max_lag = min(max_lag, N - W)
    if max_lag <= 1 or W < 2:
        return np.empty(0)
    num = fftconvolve(x[:W + max_lag], x[:W][::-1], mode="valid")[:max_lag + 1]     # Σ x[n]·x[n+l]
    c2 = np.concatenate(([0.0], np.cumsum(x ** 2)))
    e0 = c2[W] - c2[0]
    el = c2[W + np.arange(max_lag + 1)] - c2[np.arange(max_lag + 1)]
    den = np.sqrt(np.maximum(e0 * el, 1e-30))
    return num / den


def period_autocorr(x: np.ndarray, ts: float, pmin: float = 0.05, pmax: float = 60.0,
                    thresholds=(0.98, 0.95, 0.9, 0.85, 0.8, 0.7, 0.6, 0.5)) -> PeriodEstimate:
    N = x.size
    max_lag = min(int(pmax / ts), N - N // 3)
    r = norm_autocorr(x, max_lag)
    lags = np.arange(r.size) * ts
    if r.size < 3:
        return PeriodEstimate("Autocorrelación (Barshan-Eravci)", None, note="captura demasiado corta")
    lo = max(1, int(pmin / ts))
    pk, _ = find_peaks(r[lo:])
    pk = pk + lo
    for thr in thresholds:
        cand = pk[r[pk] >= thr]
        if cand.size:
            k = int(cand[0])
            # refinamiento parabólico del máximo
            if 0 < k < r.size - 1:
                y0, y1, y2 = r[k - 1], r[k], r[k + 1]
                den = y0 - 2 * y1 + y2
                frac = 0.5 * (y0 - y2) / den if den != 0 else 0.0
            else:
                frac = 0.0
            return PeriodEstimate("Autocorrelación (Barshan-Eravci)", (k + frac) * ts, float(r[k]), lags, r,
                                  f"umbral {thr:.2f}")
    return PeriodEstimate("Autocorrelación (Barshan-Eravci)", None, 0.0, lags, r, "sin máximo sobre el umbral")


def period_hps(x: np.ndarray, ts: float, pmin: float = 0.05, pmax: float = 60.0, harmonics: int = 5) -> PeriodEstimate:
    N = x.size
    nfft = int(2 ** np.ceil(np.log2(max(N, 2) * 2)))
    P = np.abs(np.fft.rfft(x - x.mean(), nfft)) ** 2
    f = np.fft.rfftfreq(nfft, ts)
    sel = (f >= 1 / pmax) & (f <= 1 / pmin)
    if not sel.any():
        return PeriodEstimate("Periodograma HPS", None, note="rango de búsqueda vacío")
    idx = np.nonzero(sel)[0]
    hps = np.zeros(idx.size)
    for h in range(1, harmonics + 1):
        j = np.clip(idx * h, 0, P.size - 1)
        hps += P[j] * (j < P.size - 1)
    k = int(np.argmax(hps))
    fk = f[idx[k]]
    # interpolación parabólica
    if 0 < k < hps.size - 1:
        y0, y1, y2 = hps[k - 1], hps[k], hps[k + 1]
        den = y0 - 2 * y1 + y2
        fk += 0.5 * (y0 - y2) / den * (f[1] - f[0]) if den != 0 else 0.0
    score = float(hps[k] / max(np.median(hps), 1e-30))
    return PeriodEstimate("Periodograma HPS", 1 / fk if fk > 0 else None, score, f[idx], hps / hps.max(),
                          f"{harmonics} armónicos")


def classify(x: np.ndarray, ts: float, period: float, M: int | None = None, beam_thr: float = 0.95,
             kurt_conical: float = 2.0, beam_min_amp: float = 0.5, helix_min_amp: float = 0.15,
             helix_thr: float = 0.85, conical_illum: float = 0.9) -> ScanTypeResult | None:
    """Periodo promediado y los 4 rasgos de Barshan & Eravci + regla de decisión."""
    L = period / ts
    # Mejora de PULPRO: el periodo promediado tiene la resolución de los pulsos (entre 2000 y 20 000
    # muestras). Con 2000 fijas, un haz de 2º a una vuelta por segundo ocupaba 2-3 muestras y la forma
    # de los lóbulos (correlación con el mayor) no se podía comparar.
    if M is None:
        M = int(np.clip(round(L), 2000, 20000))
    K = int(x.size // L)
    if K < 1 or L < 4:
        return None
    m = np.arange(M)
    segs = np.array([x[np.minimum(np.round(k * L + m * L / M).astype(int), x.size - 1)] for k in range(K)])
    # Mejora de PULPRO: cada vuelta se alinea con la de más energía por correlación circular (±10 %
    # del periodo) antes de promediar; un error pequeño en el periodo desplazaría el lóbulo vuelta a
    # vuelta y lo ensancharía en el promedio.
    ref = segs[int(np.argmax((segs ** 2).sum(axis=1)))]
    Fr = np.conj(np.fft.rfft(ref))
    lim = M // 10
    for k in range(K):
        cc = np.fft.irfft(np.fft.rfft(segs[k]) * Fr, M)
        cand = np.r_[0:lim + 1, M - lim:M]
        sh = int(cand[np.argmax(cc[cand])])
        segs[k] = np.roll(segs[k], -sh)
    xb = segs.mean(axis=0)
    if xb.max() > 0:
        xb = xb / xb.max()
    kurt = float(stats.kurtosis(xb, fisher=False))
    imax = int(np.argmax(xb))
    xr = np.roll(xb, M // 2 - imax)                         # lóbulo mayor centrado
    c = M // 2
    lo = c
    while lo > 0 and xr[lo] > 0.01:
        lo -= 1
    hi = c
    while hi < M - 1 and xr[hi] > 0.01:
        hi += 1
    y = xr[lo:hi + 1]
    V = y.size
    ext = np.concatenate((xr, xr[:V]))                      # correlación circular
    num = fftconvolve(ext, y[::-1], mode="valid")[:M]
    c2 = np.concatenate(([0.0], np.cumsum(ext ** 2)))
    den = np.sqrt(np.maximum((c2[V:V + M] - c2[:M]) * np.sum(y ** 2), 1e-30))
    rxy = num / den
    def lobes(thr):
        pk, _ = find_peaks(np.concatenate(([0], rxy, [0])), height=thr, distance=max(2, V // 2))
        pk = pk - 1
        pk = pk[(pk >= 0) & (pk < M)]
        return np.unique([(l + int(np.argmax(ext[l:l + V]))) % M for l in pk]) if pk.size else np.empty(0, int)

    centers = lobes(beam_thr)
    loose = lobes(min(helix_thr, beam_thr))
    # Mejora de PULPRO: con datos reales la correlación normalizada también «ve» lóbulos secundarios y
    # pulsos de otros emisores con forma parecida; se exige que el lóbulo llegue a −6 dB del mayor.
    all_centers = loose[xr[loose] >= helix_min_amp] if loose.size else loose
    centers = centers[xr[centers] >= beam_min_amp] if centers.size else centers
    amps = xr[centers] if centers.size else np.empty(0)
    n_beams = int(centers.size)
    amp_var = float(amps.max() - amps.min()) if n_beams >= 2 else 10000.0
    if n_beams >= 3:
        dts = np.diff(np.concatenate((centers, [centers[0] + M])))
        time_ratio = float(dts.max() / max(dts.min(), 1))
    else:
        time_ratio = 10000.0
    dyn = float(np.std(xb) / max(np.mean(xb), 1e-12))
    # Mejoras de PULPRO (validadas con el simulador de scan, Simulación → Simulador de scan de antena):
    # * cónico: el receptor está siempre dentro del haz, así que la amplitud no baja a cero en todo el
    #   periodo. Cerca del eje la modulación no es senoidal y la kurtosis pasa de 2 (2,0–2,5), pero la
    #   iluminación (fracción del periodo por encima del 30 %) sigue siendo ≈ 100 %, y en un haz que
    #   barre es pequeña.
    # * helicoidal: cada vuelta llega con otra amplitud (otro nivel de elevación) y las vueltas más
    #   bajas pueden quedar por debajo de −6 dB o no llegar; como la elevación cambia durante la vuelta,
    #   los lóbulos no tienen exactamente la forma del mayor (correlación ≈ 0,89 en vez de ≥ 0,95). Se
    #   miran los lóbulos de hasta −16 dB con correlación ≥ 0,85: si
    #   hay 3 o más, con amplitudes distintas y a intervalos iguales (como mucho un hueco de 2 o 3
    #   intervalos, la vuelta más baja), es helicoidal. Un raster de solo ida da lo mismo y tampoco se distingue.
    illum = float(np.mean(xb > 0.3))
    helix = False
    if all_centers.size >= 3:
        d_all = np.diff(np.concatenate((all_centers, [all_centers[0] + M])))
        q = d_all / max(d_all.min(), 1)
        qi = np.round(q)
        # vueltas iguales: todos los intervalos son el básico salvo, como mucho, un hueco (la vuelta más
        # baja que no llega). Un raster bidireccional alterna intervalos (p. ej. 1, 3, 1, 3) y no pasa.
        regular = bool(np.all(np.abs(q - qi) < 0.12)) and int(np.sum(qi != 1)) <= 1 and qi.max() <= 3
        a_all = xr[all_centers]
        helix = regular and float(a_all.max() - a_all.min()) >= 0.15 and d_all.min() > V
    if dyn < 0.05:
        tipo = "SIN SCAN / SEGUIMIENTO"
    elif kurt < kurt_conical or (illum >= conical_illum and n_beams <= 1):
        tipo = "CÓNICO"
    elif helix and not (n_beams == 2 and amp_var < 0.15):
        tipo = "HELICOIDAL"
    elif n_beams <= 1:
        tipo = "CIRCULAR"
    elif n_beams == 2 and amp_var < 0.15:
        tipo = "SECTORIAL"
    elif n_beams >= 3 and time_ratio < 1.3:
        tipo = "HELICOIDAL"
    else:
        tipo = "RASTER"
    # ancho del lóbulo principal a −3 dB (potencia: 10^(−3/10) en amplitud de potencia; aquí PA en V → 10^(−3/20))
    half = 10 ** (-3 / 20)
    a = c
    while a > 0 and xr[a] >= half:
        a -= 1
    b = c
    while b < M - 1 and xr[b] >= half:
        b += 1
    bw_s = (b - a) / M * period
    bw_deg = 360.0 * bw_s / period if tipo in ("CIRCULAR", "HELICOIDAL") else None
    t = (np.arange(M) - c) / M * period
    return ScanTypeResult(tipo, kurt, n_beams, amp_var, time_ratio, (centers - c) / M * period, bw_s, bw_deg,
                          t, xr, K)


def _related(p: float, q: float, tol: float) -> int:
    """k si p ≈ k·q (k = 1..4), 0 si no."""
    for k in (1, 2, 3, 4):
        if abs(p - k * q) <= tol * p:
            return k
    return 0


def consensus(estimates: list[PeriodEstimate], tol: float = 0.03) -> tuple[float | None, str]:
    """Periodo de consenso teniendo en cuenta armónicos.

    Dos estimaciones apoyan el mismo periodo si una es k veces la otra (k = 1..4): los métodos
    espectrales suelen devolver T/k (un armónico de la frecuencia de scan). Se elige el periodo
    mayor del grupo con más apoyos; sin acuerdo, el de autocorrelación.
    """
    vals = [(e.method, float(e.period)) for e in estimates if e.period]
    if not vals:
        return None, "ningún método da periodo"
    best, support = None, []
    for _, p in vals:
        agree = [(m, q) for m, q in vals if _related(p, q, tol)]
        if len(agree) > len(support) or (len(agree) == len(support) and best is not None and p > best):
            best, support = p, agree
    if len(support) >= 2:
        exact = [q for _, q in support if abs(q - best) <= tol * best]
        return float(np.mean(exact)), "coinciden: " + ", ".join(m for m, _ in support)
    ac = [p for m, p in vals if m.startswith("Autocorr")]
    return (ac[0] if ac else vals[0][1]), "sin acuerdo entre métodos"


def analyze(toa_us: np.ndarray, pa: np.ndarray, pmin: float = 0.2, pmax: float = 60.0, min_ts: float | None = None,
            smooth: int = 3, sitradiser_period: float | None = None):
    """Todas las técnicas: devuelve (estimaciones, periodo de consenso, motivo, tipo, (x, ts)).

    La rejilla es de pmin/10 (20 ms con el mínimo por defecto de 0,2 s, adecuado para antenas que giran;
    para scan cónico, 5-100 Hz, hay que bajar pmin a 0,01 s).
    """
    if min_ts is None:
        min_ts = min(0.02, pmin / 10)
    x, ts = resample(toa_us, pa, min_ts=min_ts, smooth=smooth)
    ests = [period_autocorr(x, ts, pmin, pmax), period_hps(x, ts, pmin, pmax)]
    if sitradiser_period:
        ests.append(PeriodEstimate("SITRADISER (máximos de haz)", float(sitradiser_period)))
    per, why = consensus(ests)
    typ = None
    if per:
        x_raw, ts_raw = resample(toa_us, pa, smooth=1)      # resolución de los pulsos, sin suavizar
        typ = classify(x_raw, ts_raw, per)
    return ests, per, why, typ, (x, ts)
