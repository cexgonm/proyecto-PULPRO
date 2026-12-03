"""Algoritmos de cálculo de PRI disponibles en PULPRO.

Cada algoritmo se registra con su ficha técnica (``AlgorithmInfo``), en la que
se resume qué aporta y qué empeora frente a los demás. Las fichas se basan en
la documentación del proyecto:

* "ALGORITMO CLÁSICO PRI actual en MINISDEF" y el código de SITRADISER
  (estpri/pri_saca.m, pri_star.m, pri_sup.m, sdif/*.m, dft/*.m).
* "Análisis comparativo de algoritmos de extracción de PRI" (CDIF, SDIF,
  PRI Transform, híbrido).
* "Estimación de PRI First-Look en FPGA" (DASPHOTONICS).
"""
from __future__ import annotations

import math

import numpy as np

from pulpro.pri.base import (
    AlgorithmInfo, Param, PriCandidate, PriResult, Spectrum, annotate_same_pri, erlang_background,
    find_peaks_above, histogram, is_multiple, iterative_extract, level_differences, make_candidate,
    pri_saca, pulse_rate, register,
)

# Parámetros comunes de extracción del tren (pri_saca).
P_TOL = Param("tol_frac", "Tolerancia relativa T (%)", 2.0, 0.05, 30.0, 0.25, 2, help=
              "Tolerancia de la búsqueda secuencial en % del PRI candidato.")
P_C = Param("c_min", "Pulsos coincidentes C", 5, 2, 100, 1, 0, "int",
            "Pulsos consecutivos que deben cumplir el PRI para iniciar un tren.")
P_D = Param("d_max", "Pulsos perdidos D", 3, 1, 50, 1, 0, "int",
            "PRIs consecutivos sin pulso admitidos antes de resincronizar.")
P_MINP = Param("min_pulses", "Mínimo de pulsos por tren", 10, 3, 100000, 1, 0, "int",
               "Trenes con menos pulsos se descartan.")
P_PMIN = Param("pri_min", "PRI mínimo (µs)", 2.0, 0.01, 1e7, 1.0, 3)
P_PMAX = Param("pri_max", "PRI máximo (µs)", 5000.0, 0.1, 1e7, 10.0, 3)


def _tol(p: dict, pri: float, bin_w: float = 0.0) -> float:
    return max(p["tol_frac"] / 100.0 * pri, bin_w)


# ===================================================================== CLÁSICO
@register(AlgorithmInfo(
    key="clasico",
    name="Clásico secuencial (pri_saca · SITRADISER/MINISDEF)",
    family="Búsqueda guiada",
    discovers=False,
    complexity="O(n) por tren",
    summary=("Sigue la secuencia de TOAs esperando un pulso cada PRI ± T. Necesita "
             "que el analista le dé el PRI (o que lo proponga otro método). Es el "
             "algoritmo de 'Extracción de PRIs' de SITRADISER."),
    gains=[
        "El más rápido y sencillo cuando el PRI ya se conoce (biblioteca, raster o histograma).",
        "Tolera pérdidas de pulsos (parámetro D) y resincroniza el tren.",
        "Extrae los índices exactos de cada pulso: ideal para crear la capa del emisor.",
        "Comportamiento predecible y fácil de auditar; es el código ya validado en MINISDEF.",
    ],
    losses=[
        "No descubre el PRI: sin un valor de partida no sirve (frente a CDIF, SDIF, PRI Transform).",
        "Solo PRI constante: con stagger o deslizante extrae fragmentos.",
        "Con C pequeño y entrelazado denso puede enganchar pulsos de otros emisores.",
    ],
    best_for="Seguimiento de una amenaza conocida o segunda fase tras un método de descubrimiento.",
    origin="SITRADISER v6.1 · estpri/pri_saca.m, pri_star.m, pri_sup.m",
    params=[
        Param("pri", "PRI buscado (µs)", 1000.0, 0.01, 1e7, 1.0, 4, help="PRI que se quiere extraer."),
        Param("tol_abs", "Tolerancia T (µs)", 5.0, 0.0001, 1e6, 0.5, 4,
              help="Tolerancia absoluta de la búsqueda (T en SITRADISER)."),
        P_C, P_D, P_MINP,
        Param("repetir", "Repetir hasta agotar", True, kind="bool",
              help="Tras extraer un tren vuelve a buscar el mismo PRI (varios emisores iguales)."),
    ],
    ratings=dict(precision=4, velocidad=5, perdidas=4, jitter=4, armonicos=1, densidad=2, autonomia=0),
))
def run_clasico(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("clasico")
    pri = float(p["pri"])
    T = float(p["tol_abs"])
    if pri <= T:
        raise ValueError("La tolerancia no puede ser superior al PRI (igual que en SITRADISER)")
    res.candidates = iterative_extract(toa, [pri], 0.0, T, int(p["c_min"]), int(p["d_max"]),
                                       int(p["min_pulses"]), repeat=bool(p["repetir"]), log=res.log)
    if not res.candidates:
        res.log.append("No se ha detectado ningún tren con ese PRI")
    return res


# ======================================================= SDIF SITRADISER (MCD)
@register(AlgorithmInfo(
    key="sdif_sitra",
    name="SDIF SITRADISER (histogramas + MCD)",
    family="Histograma de diferencias",
    discovers=True,
    complexity="O(n·L)",
    summary=("Calcula los histogramas de diferencias de orden 1..L, aplica el umbral "
             "exponencial de sdif_umb.m, toma el máximo de cada nivel y obtiene el PRI "
             "como máximo común divisor de los picos (sdif_pri.m)."),
    gains=[
        "Reproduce exactamente el 'Histograma de diferencias de DTOAs' del programa original.",
        "Muy rápido y sin parámetros delicados: útil como primera mirada.",
        "El MCD de los picos corrige el caso en que el máximo está en 2·PRI.",
    ],
    losses=[
        "Da un único PRI: con varios emisores solo devuelve el dominante (CDIF/SDIF M&P extraen varios).",
        "El MCD se rompe con PRIs no conmensurables o con jitter (redondeo a µs enteros).",
        "No extrae el tren por sí mismo (se completa con pri_saca).",
    ],
    best_for="Primera estimación rápida de un emisor dominante ya aislado en una capa.",
    origin="SITRADISER v6.1 · sdif/sdif.m, sdif_umb.m, sdif_pri.m",
    params=[
        Param("niveles", "Niveles de diferencia", 4, 1, 16, 1, 0, "int"),
        Param("nbins", "Nº de bins", 1000, 50, 20000, 50, 0, "int"),
        Param("pri_max", "PRI máximo (µs)", 1000.0, 1.0, 1e7, 10.0, 2,
              help="Igual que MaxPri en sdif.m"),
        Param("cte_x", "Constante x del umbral", 0.75, 0.01, 2.0, 0.05, 2),
        Param("cte_k", "Constante k del umbral", 0.95, 0.01, 5.0, 0.05, 2),
        Param("extraer", "Extraer tren con pri_saca", True, kind="bool"),
        P_TOL, P_C, P_D, P_MINP,
    ],
    ratings=dict(precision=2, velocidad=5, perdidas=3, jitter=2, armonicos=3, densidad=1, autonomia=4),
))
def run_sdif_sitra(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("sdif_sitra")
    L, nb, mx = int(p["niveles"]), int(p["nbins"]), float(p["pri_max"])
    xpri, npri = [], []
    for c in range(1, L + 1):
        d = level_differences(toa, c)
        edges = np.linspace(0.0, mx, nb)                      # hist(dtoa, 0:MaxPri/(NBin-1):MaxPri)
        step = edges[1] - edges[0]
        h, _ = np.histogram(d, bins=np.concatenate([edges - step / 2, [edges[-1] + step / 2]]))
        h = h.astype(float)
        h[0] = h[-1] = 0
        tot = h.sum()
        lam = tot / float(np.dot(h, edges)) if tot > 0 and np.dot(h, edges) > 0 else 0.0
        th = p["cte_x"] * tot * np.exp(-edges * lam / p["cte_k"])
        res.spectra.append(Spectrum(edges, h, f"Nivel {c}", th, ylabel="Nº diferencias"))
        if np.any(h > th):
            k = int(np.argmax(h))
            xpri.append(float(edges[k]))
            npri.append(float(h[k]))
            res.log.append(f"Nivel {c}: pico en {edges[k]:.3f} µs ({int(h[k])})")
        else:
            xpri.append(0.0)
            npri.append(0.0)
    g = 0
    for x in xpri:
        g = math.gcd(g, int(round(x)))
    if g == 0:
        res.log.append("Ningún nivel supera el umbral: no hay PRI")
        return res
    valid = [x for x in xpri if x > 0]
    pri = min(valid, key=lambda x: abs(x - g))
    res.log.append(f"MCD de los picos = {g} µs → PRI = {pri:.3f} µs")
    if p["extraer"]:
        cands = iterative_extract(toa, [pri], p["tol_frac"] / 100, edges[1], int(p["c_min"]),
                                  int(p["d_max"]), int(p["min_pulses"]), repeat=False, log=res.log)
        res.candidates = cands or [PriCandidate(pri=pri, pri_peak=pri, note="sin tren extraído")]
    else:
        res.candidates = [PriCandidate(pri=pri, pri_peak=pri, note="solo estimación")]
    return res


# ===================================================== umbrales de histograma
def _mp_threshold(n_bins: int, E: int, c: int, x: float, k: float) -> np.ndarray:
    """Umbral de Milojevic-Popovic x·(E − c)·exp(−τ/(k·N)), con τ en índice de bin."""
    tau = np.arange(n_bins, dtype=float)
    return x * max(E - c, 1) * np.exp(-tau / (k * n_bins))


def _hist_threshold(p: dict, x: np.ndarray, bw: float, t: np.ndarray, levels: list[int],
                    bg: np.ndarray | None = None) -> np.ndarray:
    """Umbral de detección de un histograma de diferencias (de un nivel o acumulado).

    ``bg`` permite pasar el fondo ya calculado (CDIF lo acumula nivel a nivel).
    """
    E = t.size
    if p.get("umbral_mp"):
        return _mp_threshold(x.size, E, levels[-1], p["x"], p["k"])
    if bg is None:
        bg = erlang_background(x, bw, E, pulse_rate(t), levels)
    th = bg + p["z"] * np.sqrt(bg + 1.0)
    return np.maximum(th, max(3.0, 0.5 * p["c_min"]))


P_UMB_MP = Param("umbral_mp", "Umbral Milojevic-Popovic (x, k)", False, kind="bool",
                 help="Si no se marca se usa el umbral estadístico: fondo Erlang + z·σ.")
P_Z = Param("z", "Umbral estadístico z (σ)", 5.0, 0.5, 50.0, 0.5, 1,
            help="Número de desviaciones sobre el fondo esperado de pulsos no relacionados.")


def _levels_until(t: np.ndarray, pri_max: float, max_level: int):
    """Niveles de diferencias 1..max_level mientras haya diferencias ≤ PRI máximo."""
    for c in range(1, max_level + 1):
        d = level_differences(t, c)
        if d.size == 0 or d.min() > pri_max:
            return
        yield c, d


# ======================================================================== CDIF
@register(AlgorithmInfo(
    key="cdif",
    name="CDIF (histograma acumulativo de diferencias)",
    family="Histograma de diferencias",
    discovers=True,
    complexity="O(n·L), L = niveles hasta el PRI máximo",
    summary=("Acumula los histogramas de diferencias de orden 1, 2, 3... Un pico τ es "
             "candidato si supera el umbral y 2τ también lo supera (prueba de armónicos). "
             "El tren se extrae con pri_saca y se repite con los pulsos restantes."),
    gains=[
        "El más robusto frente a pulsos perdidos y ruido: la acumulación refuerza los PRIs reales.",
        "La prueba τ/2τ elimina la mayoría de armónicos, cosa que el SDIF SITRADISER no hace.",
        "Separa varios emisores entrelazados (extrae y repite).",
    ],
    losses=[
        "Más lento que SDIF: hay que acumular todos los niveles antes de decidir.",
        "Con PRIs largos (2τ fuera de rango) la prueba de armónicos no se puede aplicar.",
        "Stagger y jitter grande (>5 %) ensanchan los picos y pueden ocultarlos.",
    ],
    best_for="Análisis offline de grabaciones con varios emisores y muchas pérdidas.",
    origin="Mardia (1989); Milojevic y Popovic (1992)",
    references=["H. K. Mardia, IEE Proc. F, 1989", "D. J. Milojevic, B. M. Popovic, IEE Proc. F, 1992"],
    params=[P_PMIN, P_PMAX,
            Param("nbins", "Nº de bins", 2000, 50, 50000, 50, 0, "int"),
            Param("niveles", "Nivel máximo", 64, 1, 2000, 1, 0, "int",
                  "Se detiene antes si todas las diferencias superan el PRI máximo."),
            P_UMB_MP, P_Z,
            Param("x", "Constante x (M-P)", 0.35, 0.01, 2.0, 0.05, 2),
            Param("k", "Constante k (M-P)", 0.3, 0.01, 5.0, 0.05, 2),
            P_TOL, P_C, P_D, P_MINP],
    ratings=dict(precision=4, velocidad=3, perdidas=5, jitter=3, armonicos=4, densidad=4, autonomia=5),
))
def run_cdif(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("cdif")
    remaining = np.arange(toa.size)
    nb = int(p["nbins"])
    tested: set = set()
    for _round in range(60):
        if remaining.size < int(p["min_pulses"]):
            break
        t = toa[remaining]
        H = np.zeros(nb)
        BG = np.zeros(nb)
        rate = pulse_rate(t)
        found = False
        x = bw = th = None
        for c, d in _levels_until(t, p["pri_max"], int(p["niveles"])):
            x, h, bw = histogram(d, p["pri_min"], p["pri_max"], nb)
            H += h
            BG += erlang_background(x, bw, t.size, rate, [c])
            th = _hist_threshold(p, x, bw, t, list(range(1, c + 1)), bg=BG)
            for tau, _hgt in sorted(find_peaks_above(x, H, th)):
                key = (int(round(tau / bw)), remaining.size)
                if key in tested:
                    continue
                j2 = int(round((2 * tau - p["pri_min"]) / bw))
                if j2 < nb and not (H[max(j2 - 1, 0):j2 + 2] > th[max(j2 - 1, 0):j2 + 2]).any():
                    continue                                   # no pasa la prueba de armónicos
                tested.add(key)
                loc = pri_saca(t, tau, _tol(p, tau, bw), int(p["c_min"]), int(p["d_max"]))
                if loc.size >= int(p["min_pulses"]):
                    idx = remaining[loc]
                    cand = make_candidate(toa, idx, tau)
                    res.candidates.append(cand)
                    res.log.append(f"Nivel {c}: τ={tau:.3f} → PRI {cand.pri:.4f} µs, {idx.size} pulsos")
                    remaining = np.setdiff1d(remaining, idx, assume_unique=True)
                    found = True
                    break
            if found:
                break
        if _round == 0 and x is not None:
            res.spectra.append(Spectrum(x, H, "CDIF acumulado", th, ylabel="Nº diferencias"))
        if not found:
            break
    annotate_same_pri(res.candidates, p["tol_frac"] / 100)
    if not res.candidates:
        res.log.append("Ningún candidato supera el umbral y la prueba de armónicos")
    return res


# ===================================================================== SDIF M&P
@register(AlgorithmInfo(
    key="sdif",
    name="SDIF (histograma secuencial de diferencias)",
    family="Histograma de diferencias",
    discovers=True,
    complexity="O(n·L), decide nivel a nivel",
    summary=("Analiza cada nivel de diferencias por separado. En el nivel 1 solo acepta "
             "si hay un único pico; en niveles superiores prueba los picos de menor a "
             "mayor, descartando los múltiplos de otro pico (subarmónicos). El tren se "
             "extrae con pri_saca y se vuelve a empezar."),
    gains=[
        "Más rápido que CDIF: suele decidir en los primeros niveles sin acumular.",
        "Necesita menos memoria (un histograma cada vez).",
        "Extrae varios emisores, a diferencia del SDIF SITRADISER.",
    ],
    losses=[
        "Algo menos robusto que CDIF con muchas pérdidas: un nivel aislado tiene menos cuentas.",
        "El umbral necesita ajuste fino en entornos densos.",
        "Mismo problema que CDIF con stagger y jitter grande.",
    ],
    best_for="Equilibrio velocidad/precisión; precálculo en tiempo casi real.",
    origin="Milojevic y Popovic (1992)",
    references=["D. J. Milojevic, B. M. Popovic, 'Improved algorithm for the deinterleaving of radar pulses', IEE Proc. F, 1992"],
    params=[P_PMIN, P_PMAX,
            Param("nbins", "Nº de bins", 2000, 50, 50000, 50, 0, "int"),
            Param("niveles", "Nivel máximo", 16, 1, 2000, 1, 0, "int"),
            P_UMB_MP, P_Z,
            Param("x", "Constante x (M-P)", 0.25, 0.01, 2.0, 0.05, 2),
            Param("k", "Constante k (M-P)", 0.3, 0.01, 5.0, 0.05, 2),
            P_TOL, P_C, P_D, P_MINP],
    ratings=dict(precision=4, velocidad=4, perdidas=4, jitter=3, armonicos=3, densidad=3, autonomia=5),
))
def run_sdif(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("sdif")
    remaining = np.arange(toa.size)
    nb = int(p["nbins"])
    tol_f = p["tol_frac"] / 100
    for _round in range(60):
        if remaining.size < int(p["min_pulses"]):
            break
        t = toa[remaining]
        found = False
        for c, d in _levels_until(t, p["pri_max"], int(p["niveles"])):
            x, h, bw = histogram(d, p["pri_min"], p["pri_max"], nb)
            th = _hist_threshold(p, x, bw, t, [c])
            if _round == 0 and c <= 6:
                res.spectra.append(Spectrum(x, h, f"Nivel {c}", th, ylabel="Nº diferencias"))
            peaks = sorted(find_peaks_above(x, h, th))
            if not peaks:
                continue
            if c == 1 and len(peaks) > 1:
                continue                                   # regla del nivel 1
            taus: list[float] = []
            for tau, _ in peaks:
                if any(is_multiple(tau, s, max(tol_f, bw / s)) for s in taus):
                    continue                               # subarmónico de otro pico
                taus.append(tau)
            for tau in taus:
                loc = pri_saca(t, tau, _tol(p, tau, bw), int(p["c_min"]), int(p["d_max"]))
                if loc.size >= int(p["min_pulses"]):
                    idx = remaining[loc]
                    cand = make_candidate(toa, idx, tau)
                    res.candidates.append(cand)
                    res.log.append(f"Nivel {c}: τ={tau:.3f} → PRI {cand.pri:.4f} µs, {idx.size} pulsos")
                    remaining = np.setdiff1d(remaining, idx, assume_unique=True)
                    found = True
                    break
            if found:
                break
        if not found:
            break
    annotate_same_pri(res.candidates, tol_f)
    if not res.candidates:
        res.log.append("Ningún nivel ha producido un tren válido")
    return res


# ================================================================ PRI TRANSFORM
def pri_transform(toa: np.ndarray, pri_min: float, pri_max: float, nbins: int, eps: float,
                  block_periods: float, max_pairs: int = 8_000_000,
                  pairs: tuple[np.ndarray, np.ndarray] | None = None
                  ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """PRI Transform con tolerancia de jitter y origen de fase por bloques.

    D(τ_k) = Σ_bloques | Σ_{pares del bloque} exp(2πi (t_n − O) / (t_n − t_m)) |

    * La fase hace que los pares de un tren de PRI τ sumen en fase y que los de
      2τ, 3τ... alternen y se cancelen (supresión de armónicos).
    * Cada par contribuye a los bins dentro de ±eps·τ (tolerancia de jitter).
    * El origen O se reinicia cada ``block_periods`` PRIs: así el jitter
      acumulado no destruye la coherencia de fase en capturas largas.

    Devuelve (τ_k, |D|, nº de pares por bin, ruido esperado por bin).
    """
    edges = np.linspace(pri_min, pri_max, int(nbins) + 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    bw = edges[1] - edges[0]
    nb = centers.size
    z = np.zeros(nb)
    if pairs is None:
        pairs = pulse_pairs(toa, pri_min * (1 - eps), pri_max * (1 + eps), max_pairs)
    tn, d = pairs
    sel = (d >= pri_min * (1 - eps)) & (d <= pri_max * (1 + eps))
    tn, d = tn[sel], d[sel]
    if d.size == 0:
        return centers, z, z.copy(), z.copy()
    t0 = float(toa[0])
    k0 = np.floor((d - pri_min) / bw).astype(np.int64)
    w = np.minimum(np.ceil(eps * d / bw).astype(np.int64), 64)
    reps = 2 * w + 1
    rep_idx = np.repeat(np.arange(d.size), reps)
    start = np.repeat(np.cumsum(reps) - reps, reps)
    offs = np.arange(rep_idx.size) - start - np.repeat(w, reps)
    kk = k0[rep_idx] + offs
    ok = (kk >= 0) & (kk < nb)
    kk, rep_idx = kk[ok], rep_idx[ok]
    if kk.size == 0:
        return centers, z, z.copy(), z.copy()
    # El bloque y su origen se calculan con el centro del bin (no con la DTOA de
    # cada par, que lleva jitter): así todos los pares de un bin comparten origen.
    L = block_periods * centers[kk]
    tnr = tn[rep_idx]
    bb = np.floor((tnr - t0) / L).astype(np.int64)
    ph = np.exp(2j * np.pi * (tnr - (t0 + bb * L)) / d[rep_idx])
    span = int(bb.max()) + 1
    key = kk * span + bb
    if nb * span <= 4_000_000:
        # Acumulación directa por (bin, bloque): mucho más rápida que np.unique.
        re = np.bincount(key, weights=ph.real, minlength=nb * span)
        im = np.bincount(key, weights=ph.imag, minlength=nb * span)
        cnt = np.bincount(key, minlength=nb * span).astype(float)
        used = cnt > 0
        re, im, cnt = re[used], im[used], cnt[used]
        kb = np.nonzero(used)[0] // span
    else:
        uniq, inv = np.unique(key, return_inverse=True)
        re = np.bincount(inv, weights=ph.real)
        im = np.bincount(inv, weights=ph.imag)
        cnt = np.bincount(inv).astype(float)
        kb = uniq // span
    mag = np.bincount(kb, weights=np.hypot(re, im), minlength=nb)
    C = np.bincount(kb, weights=cnt, minlength=nb)
    noise = np.bincount(kb, weights=0.886 * np.sqrt(cnt), minlength=nb)
    return centers, mag, C, noise


def pulse_pairs(toa: np.ndarray, dmin: float, dmax: float, max_pairs: int = 8_000_000
                ) -> tuple[np.ndarray, np.ndarray]:
    """Todos los pares (t_n, t_n − t_m) con diferencia en [dmin, dmax]."""
    tn_l, d_l = [], []
    total = 0
    lag = 1
    while lag < toa.size:
        d = toa[lag:] - toa[:-lag]
        if d.min() > dmax:
            break
        m = (d >= dmin) & (d <= dmax)
        if np.any(m):
            tn_l.append(toa[lag:][m])
            d_l.append(d[m])
            total += int(m.sum())
            if total > max_pairs:
                break
        lag += 1
    if not tn_l:
        return np.empty(0), np.empty(0)
    return np.concatenate(tn_l), np.concatenate(d_l)


@register(AlgorithmInfo(
    key="pri_transform",
    name="PRI Transform (Nishiguchi-Kobayashi, con tolerancia de jitter)",
    family="Transformada",
    discovers=True,
    complexity="O(n·m), m = pulsos en la ventana de PRI máximo",
    summary=("Suma los pares de pulsos con una fase compleja que depende del PRI: los "
             "PRIs reales se suman en fase y sus armónicos (2τ, 3τ...) se cancelan. La "
             "versión implementada admite jitter (bins solapados) y reinicia el origen "
             "de fase por bloques."),
    gains=[
        "Suprime los armónicos de forma natural, sin pruebas τ/2τ (mejor que CDIF/SDIF).",
        "Espectro limpio: muy útil para ver de un vistazo cuántos PRIs hay.",
        "Detecta el PRI de trama de un stagger (los sub-PRIs se cancelan).",
    ],
    losses=[
        "Más lento que los histogramas: trabaja con todos los pares dentro del PRI máximo.",
        "Más sensible al jitter que CDIF/SDIF: con jitter alto hay que acortar el bloque y pierde ganancia.",
        "Por sí solo no asigna pulsos: la extracción se hace con pri_saca.",
    ],
    best_for="Señales de buena calidad y PRI estable; confirmar candidatos de otros métodos.",
    origin="Nishiguchi y Kobayashi (2000), modificada",
    references=["K. Nishiguchi, M. Kobayashi, 'Improved algorithm for estimating pulse repetition intervals', IEEE Trans. AES, 2000"],
    params=[P_PMIN, P_PMAX,
            Param("nbins", "Nº de bins", 2000, 50, 50000, 50, 0, "int"),
            Param("eps", "Tolerancia de jitter ε (%)", 0.5, 0.0, 20.0, 0.25, 2),
            Param("bloque", "Bloque de fase (nº de PRIs)", 20, 1, 100000, 5, 0, "int",
                  "Cuántos PRIs se mantiene el origen de fase. Más largo = más ganancia, menos tolerancia al jitter."),
            Param("beta", "Umbral β·(nº pares)", 0.5, 0.0, 1.0, 0.05, 2,
                  help="Fracción mínima de pares en fase (coherencia)."),
            Param("gamma", "Umbral γ·ruido", 1.5, 0.0, 50.0, 0.25, 2,
                  help="Múltiplo del módulo esperado si las fases fueran aleatorias."),
            Param("extraer", "Extraer trenes con pri_saca", True, kind="bool"),
            P_TOL, P_C, P_D, P_MINP],
    ratings=dict(precision=5, velocidad=2, perdidas=3, jitter=2, armonicos=5, densidad=3, autonomia=5),
))
def run_pri_transform(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("pri_transform")
    eps = p["eps"] / 100
    x, mag, cnt, noise = pri_transform(toa, p["pri_min"], p["pri_max"], int(p["nbins"]), eps, p["bloque"])
    th = np.maximum(np.maximum(p["beta"] * cnt, p["gamma"] * noise), max(3.0, p["min_pulses"] * 0.5))
    res.spectra.append(Spectrum(x, mag, "|D(τ)| PRI Transform", th, kind="line", ylabel="|D|"))
    res.spectra.append(Spectrum(x, cnt, "Nº de pares por bin", None, kind="line", ylabel="pares"))
    peaks = find_peaks_above(x, mag, th)
    peaks.sort(key=lambda t: -t[1])
    taus: list[tuple[float, float]] = []
    for tau, hgt in peaks:
        if any(is_multiple(tau, s, max(eps, 0.01)) for s, _ in taus):
            continue
        taus.append((tau, hgt))
    res.log.append("Picos: " + ", ".join(f"{t:.3f}" for t, _ in sorted(taus)) if taus else "Sin picos sobre el umbral")
    if p["extraer"] and taus:
        bw = x[1] - x[0]
        res.candidates = iterative_extract(toa, [t for t, _ in taus], p["tol_frac"] / 100, bw,
                                           int(p["c_min"]), int(p["d_max"]), int(p["min_pulses"]),
                                           repeat=True, log=res.log)
    else:
        res.candidates = [PriCandidate(pri=t, pri_peak=t, score=h, note="pico de la transformada")
                          for t, h in taus]
    return res


# ============================================================= DFT SITRADISER
def _filtmax(x: np.ndarray, w: int) -> np.ndarray:
    """1 donde x es el máximo de una ventana centrada de w puntos (filtmax.m)."""
    from numpy.lib.stride_tricks import sliding_window_view
    h = w // 2
    pad = np.pad(x, h, mode="constant", constant_values=-np.inf)
    win = sliding_window_view(pad, w)
    return (x >= win.max(axis=1)) & (x > 0)


@register(AlgorithmInfo(
    key="dft",
    name="Espectral DFT de TOAs (SITRADISER)",
    family="Transformada",
    discovers=True,
    complexity="O(n·P), P = puntos de PRI evaluados",
    summary=("DFT-Welch de los TOA (dftwelch.m): para cada PRI de prueba P promedia "
             "|Σ exp(−2πi·toa/P)|/N sobre bloques de N pulsos. Un tren con PRI T da picos "
             "en T, T/2, T/3... El PRI es el mayor P cuyos subarmónicos aparecen al menos "
             "C veces (dftpri.m)."),
    gains=[
        "Robusto frente a pulsos perdidos: un pulso que falta apenas reduce el módulo.",
        "No hay armónico en 2T (el módulo es casi nulo), a diferencia de los histogramas.",
        "Es la herramienta DFT del programa original, útil para comparar resultados.",
    ],
    losses=[
        "Compromiso del bloque: con N pequeño pierde resolución en PRI; con N grande es sensible al jitter.",
        "El umbral fijo (0,15) supone un emisor dominante: con mezclas pierde los emisores débiles (frente a CDIF/SDIF).",
        "Con varios emisores aparecen muchos picos y la búsqueda de subarmónicos se confunde.",
    ],
    best_for="Emisor aislado con PRI estable y muchas pérdidas.",
    origin="SITRADISER v6.1 · dft/appdft.m, dftpri.m",
    params=[P_PMIN, P_PMAX,
            Param("npuntos", "Puntos de PRI", 2000, 100, 50000, 100, 0, "int"),
            Param("npulsos", "Pulsos por bloque (Welch)", 64, 8, 4096, 8, 0, "int",
                  "N de dftwelch.m: la DFT se calcula en bloques de N pulsos y se promedia."),
            Param("armonicos", "Subarmónicos C", 3, 1, 10, 1, 0, "int"),
            Param("tol_arm", "Tolerancia subarmónicos (%)", 1.0, 0.1, 10, 0.1, 2),
            Param("extraer", "Extraer trenes con pri_saca", True, kind="bool"),
            P_TOL, P_C, P_D, P_MINP],
    ratings=dict(precision=3, velocidad=3, perdidas=4, jitter=3, armonicos=4, densidad=2, autonomia=4),
))
def run_dft(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("dft")
    P = np.linspace(p["pri_min"], p["pri_max"], int(p["npuntos"]))
    N = int(p["npulsos"])
    X = np.zeros(P.size)
    if toa.size <= N:
        blocks = [toa]
    else:
        nblk = toa.size // N
        blocks = [toa[i * N:(i + 1) * N] for i in range(nblk)]
    invP = 1.0 / P
    for tb in blocks:
        t = tb - tb[0]
        ang = 2 * np.pi * np.outer(invP, t)
        X += np.hypot(np.cos(ang).sum(axis=1), np.sin(ang).sum(axis=1)) / tb.size
    X /= len(blocks)
    res.spectra.append(Spectrum(P, X, "|DFT-Welch| de los TOA", None, kind="line", ylabel="módulo"))
    # dftpri.m
    Xs = X.copy()
    mn = np.sort(Xs)[int(np.ceil(Xs.size * 0.75)) - 1]
    Xs[Xs < mn] = 0
    sel = np.where(_filtmax(Xs, 7))[0]
    Pmx, Xmx = list(P[sel][::-1]), list(Xs[sel][::-1])         # orden descendente de P
    keep = [(a, b) for a, b in zip(Pmx, Xmx) if b >= 0.15]
    found = []
    tol = p["tol_arm"] / 100
    while keep:
        pri = keep[0][0]
        T = pri * tol
        used, c = [], 1
        for n, (pp, _) in enumerate(keep):
            err = pp - pri / c
            if err < -T / c:
                break
            if err > T / c:
                continue
            used.append(n)
            c += 1
        if len(used) >= int(p["armonicos"]):
            found.append((pri, keep[0][1]))
            res.log.append(f"PRI {pri:.3f} µs con {len(used)} subarmónicos")
        keep = [k for i, k in enumerate(keep) if i not in used] if used else keep[1:]
    if not found:
        res.log.append("No se encuentran PRIs con suficientes subarmónicos")
        return res
    if p["extraer"]:
        res.candidates = iterative_extract(toa, [f for f, _ in sorted(found, key=lambda z: -z[1])],
                                           p["tol_frac"] / 100, P[1] - P[0], int(p["c_min"]),
                                           int(p["d_max"]), int(p["min_pulses"]), repeat=True, log=res.log)
    else:
        res.candidates = [PriCandidate(pri=f, pri_peak=f, score=s, note="pico DFT") for f, s in found]
    return res


# ================================================================ STREAMING
@register(AlgorithmInfo(
    key="streaming",
    name="First-look en streaming (FPGA DASPHOTONICS)",
    family="Seguimiento pulso a pulso",
    discovers=True,
    complexity="O(n·K), K = pistas activas",
    summary=("Procesa los pulsos de uno en uno, como la FPGA: mantiene varias hipótesis "
             "(pistas) de PRI que se refuerzan cuando llega un pulso a k·PRI ± T y se "
             "crean nuevas a partir de las últimas DTOA. Da un PRI_precalc y una "
             "confianza para cada pulso."),
    gains=[
        "Único método que funciona pulso a pulso, sin almacenar la captura (tiempo real).",
        "Proporciona PRI y confianza por pulso: se puede representar PRI_precalc frente a TOA.",
        "Sigue PRIs que cambian lentamente (deslizantes), cosa que los histogramas no hacen.",
    ],
    losses=[
        "Menos preciso que los métodos batch: decide con información parcial.",
        "Con mucho entrelazado crea hipótesis falsas (armónicos, mezclas) que hay que depurar.",
        "Los valores son orientativos (no vinculantes), como indica el documento FPGA.",
    ],
    best_for="Metadato PRI rápido durante la captura; vista previa antes del análisis fino.",
    origin="Documento técnico 'PRI First-Look en FPGA' (DASPHOTONICS, 2025)",
    params=[P_PMIN, P_PMAX,
            Param("tol_frac", "Tolerancia T (%)", 1.0, 0.05, 30, 0.25, 2),
            Param("c_lock", "Coincidencias para LOCKED (C)", 6, 2, 100, 1, 0, "int"),
            Param("d_max", "Pérdidas admitidas (D)", 3, 1, 50, 1, 0, "int"),
            Param("historia", "DTOA de los últimos pulsos", 6, 1, 32, 1, 0, "int",
                  "Pulsos anteriores con los que se crean hipótesis (tolera entrelazado)."),
            Param("max_pistas", "Pistas máximas", 48, 2, 512, 1, 0, "int"),
            Param("ganancia", "Ganancia de seguimiento", 0.1, 0.0, 1.0, 0.05, 2),
            Param("cobertura", "Cobertura mínima del tren", 0.5, 0.0, 1.0, 0.05, 2),
            Param("min_pulses", "Mínimo de pulsos por tren", 20, 3, 100000, 1, 0, "int")],
    ratings=dict(precision=2, velocidad=4, perdidas=3, jitter=4, armonicos=2, densidad=2, autonomia=4),
))
def run_streaming(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("streaming")
    tol_f = p["tol_frac"] / 100
    D = int(p["d_max"])
    tracks: list[dict] = []
    pri_pp = np.full(toa.size, np.nan)
    conf_pp = np.zeros(toa.size)
    next_id = 0
    for n, t in enumerate(toa):
        best, best_key = None, None
        for tr in tracks:
            dt = t - tr["last"]
            k = int(round(dt / tr["pri"]))
            if k < 1 or k > D + 1:
                continue
            err = abs(dt - k * tr["pri"])
            if err <= tol_f * tr["pri"]:
                key = (not tr["locked"], k, err)          # preferimos pistas LOCKED y k pequeño
                if best_key is None or key < best_key:
                    best, best_key = tr, key
        if best is not None:
            k = int(round((t - best["last"]) / best["pri"]))
            best["pri"] += p["ganancia"] * ((t - best["last"]) / k - best["pri"])
            best["last"] = t
            best["hits"] += 1
            best["miss"] += k - 1
            best["pulses"].append(n)
            if best["hits"] >= int(p["c_lock"]):
                best["locked"] = True
        else:
            locked = [tr for tr in tracks if tr["locked"]]
            for j in range(1, int(p["historia"]) + 1):
                if n - j < 0:
                    break
                dt = t - toa[n - j]
                if not (p["pri_min"] <= dt <= p["pri_max"]):
                    continue
                if any(abs(dt - tr["pri"]) <= tol_f * tr["pri"] for tr in tracks):
                    continue
                if any(is_multiple(dt, tr["pri"], tol_f) or is_multiple(tr["pri"], dt, tol_f) for tr in locked):
                    continue                              # armónico o subarmónico de una pista LOCKED
                tracks.append({"id": next_id, "pri": dt, "last": t, "hits": 1, "miss": 0,
                               "locked": False, "pulses": [n - j, n]})
                next_id += 1
        alive = [tr for tr in tracks
                 if (tr["locked"] and (t - tr["last"]) <= 20 * (D + 1) * tr["pri"])
                 or (not tr["locked"] and (t - tr["last"]) <= (D + 1.5) * tr["pri"])]
        if len(alive) > int(p["max_pistas"]):
            alive.sort(key=lambda tr: (tr["locked"], tr["hits"]), reverse=True)
            alive = alive[:int(p["max_pistas"])]
        tracks = alive
        if best is not None and best["locked"]:
            pri_pp[n] = best["pri"]
            conf_pp[n] = best["hits"] / (best["hits"] + best["miss"])
    res.per_pulse = {"PRI_precalc": pri_pp, "PRI_conf": conf_pp}
    res.spectra.append(Spectrum(toa, pri_pp, "PRI_precalc por pulso", None, kind="scatter",
                                xlabel="TOA (µs)", ylabel="PRI (µs)"))
    used: set = set()
    kept: list[PriCandidate] = []
    for tr in sorted(tracks, key=lambda tr: -tr["hits"]):
        if not tr["locked"]:
            continue
        idx = np.array(sorted(set(tr["pulses"]) - used), dtype=np.int64)
        if idx.size < int(p["min_pulses"]):
            continue
        cand = make_candidate(toa, idx, tr["pri"], note="pista LOCKED")
        if not np.isfinite(cand.coverage) or cand.coverage < p["cobertura"]:
            continue
        if any(is_multiple(cand.pri, c.pri, tol_f) or is_multiple(c.pri, cand.pri, tol_f) for c in kept):
            continue
        used.update(idx.tolist())
        kept.append(cand)
    res.candidates = sorted(kept, key=lambda c: -c.n_pulses)
    annotate_same_pri(res.candidates, tol_f)
    res.log.append(f"{len([t for t in tracks if t['locked']])} pistas LOCKED de {len(tracks)} activas; "
                   f"{len(res.candidates)} trenes válidos")
    return res


# ===================================================================== HÍBRIDO
@register(AlgorithmInfo(
    key="hibrido",
    name="Híbrido: SDIF → PRI Transform → pri_saca",
    family="Combinado",
    discovers=True,
    complexity="SDIF + transformada local",
    summary=("Recomendación del análisis comparativo: SDIF propone candidatos con un "
             "umbral bajo, la PRI Transform los confirma en un entorno de ±10 % (descarta "
             "armónicos y afina el valor) y pri_saca extrae cada tren."),
    gains=[
        "Combina la velocidad del SDIF con el rechazo de armónicos de la PRI Transform.",
        "La transformada solo se calcula alrededor de los candidatos: más rápida que completa.",
        "La extracción final con pri_saca mantiene la trazabilidad pulso a pulso.",
    ],
    losses=[
        "Hereda las limitaciones del SDIF: si SDIF no propone un PRI, no se encontrará.",
        "Más parámetros que ajustar (los de ambos métodos).",
        "Igual que los demás, no resuelve stagger complejos sin un análisis posterior.",
    ],
    best_for="Uso general offline cuando se quiere un resultado fiable sin ajustar mucho.",
    origin="Análisis comparativo de algoritmos de extracción de PRI (doc. del proyecto)",
    params=[P_PMIN, P_PMAX,
            Param("nbins", "Nº de bins SDIF", 2000, 50, 50000, 50, 0, "int"),
            Param("niveles", "Nivel máximo SDIF", 16, 1, 2000, 1, 0, "int"),
            P_UMB_MP,
            Param("z", "Umbral SDIF z (bajo)", 3.0, 0.5, 50, 0.5, 1),
            Param("x", "Constante x (M-P)", 0.15, 0.01, 2.0, 0.05, 2),
            Param("k", "Constante k (M-P)", 0.3, 0.01, 5.0, 0.05, 2),
            Param("eps", "Jitter PRI Transform ε (%)", 0.5, 0.0, 20, 0.25, 2),
            Param("bloque", "Bloque de fase (nº de PRIs)", 20, 1, 100000, 5, 0, "int"),
            Param("beta", "Umbral PRI Transform β", 0.5, 0.0, 1.0, 0.05, 2),
            Param("max_cand", "Candidatos SDIF a confirmar", 25, 1, 500, 1, 0, "int"),
            P_TOL, P_C, P_D, P_MINP],
    ratings=dict(precision=5, velocidad=3, perdidas=4, jitter=3, armonicos=5, densidad=4, autonomia=5),
))
def run_hibrido(toa: np.ndarray, p: dict) -> PriResult:
    res = PriResult("hibrido")
    nb = int(p["nbins"])
    found: list[tuple[float, float]] = []          # (τ, altura / umbral)
    for c, d in _levels_until(toa, p["pri_max"], int(p["niveles"])):
        x, h, bw = histogram(d, p["pri_min"], p["pri_max"], nb)
        th = _hist_threshold(p, x, bw, toa, [c])
        if c <= 6:
            res.spectra.append(Spectrum(x, h, f"SDIF nivel {c}", th, ylabel="Nº diferencias"))
        for tau, hgt in find_peaks_above(x, h, th):
            j = min(int((tau - p["pri_min"]) / bw), nb - 1)
            ratio = hgt / max(th[j], 1e-9)
            near = [i for i, (q, _) in enumerate(found) if abs(tau - q) <= max(0.01 * q, bw)]
            if near:
                i = near[0]
                found[i] = (found[i][0], max(found[i][1], ratio))
            else:
                found.append((tau, ratio))
    found.sort(key=lambda z: -z[1])
    cands = [q for q, _ in found[:int(p["max_cand"])]]
    res.log.append(f"SDIF: {len(found)} candidatos, se confirman los {len(cands)} más fuertes: "
                   + ", ".join(f"{c:.2f}" for c in sorted(cands)))
    eps = p["eps"] / 100
    scored: list[tuple[float, float]] = []
    tn_all, d_all = pulse_pairs(toa, p["pri_min"] * 0.9 * (1 - eps), p["pri_max"] * 1.1 * (1 + eps))
    order = np.argsort(d_all)
    tn_all, d_all = tn_all[order], d_all[order]
    for q in sorted(cands):
        lo, hi = max(q * 0.9, p["pri_min"]), min(q * 1.1, p["pri_max"])
        a, b = np.searchsorted(d_all, [lo * (1 - eps), hi * (1 + eps)])
        x, mag, cnt, noise = pri_transform(toa, lo, hi, 200, eps, p["bloque"],
                                           pairs=(tn_all[a:b], d_all[a:b]))
        if cnt.max() == 0:
            continue
        k = int(np.argmax(mag))
        ok = mag[k] >= max(p["beta"] * cnt[k], 1.5 * noise[k], 0.5 * p["min_pulses"])
        res.log.append(f"  τ={q:.3f}: PRI Transform {'confirma' if ok else 'rechaza'} "
                       f"({x[k]:.3f} µs, |D|={mag[k]:.1f}, pares={cnt[k]:.0f})")
        if ok:
            scored.append((float(x[k]), float(mag[k])))
    confirmed: list[tuple[float, float]] = []
    for pri, mag in sorted(scored, key=lambda z: -z[1]):
        if any(abs(pri - c) <= max(eps, 0.01) * c or is_multiple(pri, c, max(eps, 0.01)) for c, _ in confirmed):
            continue
        confirmed.append((pri, mag))
    res.candidates = iterative_extract(toa, [c for c, _ in confirmed], p["tol_frac"] / 100, 0.0,
                                       int(p["c_min"]), int(p["d_max"]), int(p["min_pulses"]),
                                       repeat=True, log=res.log)
    return res
