"""Simulador de scan de antena: port de SITRADISER/simscan (appsimscan.m, sim_scan.m, nivel_pa).

El original era didáctico: dibujaba en 3D el apuntamiento del transmisor y el nivel recibido en el
sensor, con un paso fijo de 10 ms, y no grababa nada. PULPRO conserva la misma cinemática y además
genera un **tren de pulsos** (TOA, PA) con la PRI que se elija, para:

* abrirlo en el editor y usar Análisis → Scan, y
* probar el clasificador de tipo de scan (kurtosis, lóbulos… de Barshan & Eravci, ``scan_ae``)
  con todos los tipos y comparar con la verdad (``test_classifier``).

Tipos (mismo orden y fórmulas que sim_scan.m):

== ===================================  ============================================
 0 Fijo                                 apunta siempre a «Direc. TX»
 1 Circular                             vuelta completa en el periodo
 2 Helicoidal                           circular subiendo de nivel cada vuelta
 3 Sectorial (bidireccional)            ida y vuelta en el sector (periodo = ida+vuelta)
 4 Sectorial (unidireccional)           solo ida
 5 Raster horizontal (bidireccional)    N niveles, ida y vuelta en cada uno
 6 Raster horizontal (unidireccional)   N niveles, solo ida
 7 Cónico                               cono de semiángulo «sector»/2 inclinado 45º
== ===================================  ============================================

Corrección respecto al original: ``nivel_pa`` daba la amplitud recibida como 20·log10(g / A), con g la
ganancia del haz y A la «amplitud de transmisión» (nivel de elevación del raster/helicoidal o altura
del cono), así que los niveles más bajos llegaban **más fuertes**. Aquí es 20·log10(g · A).
Mejora de PULPRO: PRI elegible (el original muestreaba cada 10 ms, 1–2 muestras por lóbulo con un haz
de 5º a 1 vuelta/s), ruido de amplitud y pérdida de pulsos por sensibilidad. El original no perdía
pulsos: fuera del haz los recibía con el suelo de −15 dB. Con ese suelo el clasificador no encuentra
los lóbulos (espera ceros donde no se reciben pulsos), así que por defecto los pulsos por debajo del
suelo se pierden, como en un receptor real; la casilla «Recibir siempre (suelo del original)» vuelve
al comportamiento de SITRADISER.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCAN_TIPOS = ("Fijo", "Circular", "Helicoidal", "Sectorial (bidireccional)", "Sectorial (unidireccional)",
              "Raster horizontal (bidireccional)", "Raster horizontal (unidireccional)", "Cónico")
# Clase que debería dar el clasificador de scan_ae para cada tipo simulado. Un sector unidireccional
# tiene un solo lóbulo por periodo, como el circular, y un raster de solo ida pasa por el receptor una
# vez por barra a intervalos iguales, como el helicoidal: el clasificador no puede distinguirlos.
EXPECTED = {0: ("SIN SCAN / SEGUIMIENTO",), 1: ("CIRCULAR",), 2: ("HELICOIDAL",), 3: ("SECTORIAL",),
            4: ("CIRCULAR",), 5: ("RASTER",), 6: ("RASTER", "HELICOIDAL"),
            7: ("CÓNICO",)}
MIN_PA_DB = -15.0                      # suelo de nivel_pa.m


@dataclass
class ScanCfg:
    tipo: int = 3
    periodo_s: float = 1.0
    haz_deg: float = 10.0
    dur_s: float = 3.0
    dir_rx_deg: float = 0.0
    niveles: int = 4
    dir_tx_deg: float = 0.0
    sector_deg: float = 90.0
    # tren de pulsos (mejora de PULPRO)
    pri_us: float = 1000.0
    jitter_pct: float = 0.0
    pa_max_v: float = 1.0
    ruido_db: float = 0.0
    suelo_db: float = MIN_PA_DB
    perder_bajo_suelo: bool = True
    pw_us: float = 1.0
    pf_mhz: float = 9400.0
    semilla: int = 0

    def validate(self) -> list[str]:
        e = []
        if self.dur_s <= 0:
            e.append("La duración de la simulación debe ser mayor que cero")
        if self.periodo_s <= 0 and self.tipo != 0:
            e.append("El periodo de scan debe ser mayor que cero")
        if not 0 <= self.dir_tx_deg <= 360 or not 0 <= self.dir_rx_deg <= 360:
            e.append("Los apuntamientos deben estar entre 0 y 360 grados")
        if self.pri_us <= 0:
            e.append("La PRI debe ser mayor que cero")
        elif self.dur_s * 1e6 / self.pri_us > 20e6:
            e.append("Demasiados pulsos (más de 20 millones): suba la PRI o baje la duración")
        if self.haz_deg <= 0:
            e.append("El ancho de haz debe ser mayor que cero")
        return e


def kinematics(c: ScanCfg, t: np.ndarray) -> tuple[np.ndarray, np.ndarray, str]:
    """Dirección del transmisor Dt (rad) y «amplitud de transmisión» At en los instantes t (s)."""
    d0 = np.deg2rad(c.dir_tx_deg)
    T, St, N = c.periodo_s, c.sector_deg, max(1, int(c.niveles))
    one = np.ones_like(t)
    tipo = c.tipo
    if tipo == 0:
        return d0 * one, one, "Scan de tipo FIJO"
    if tipo == 1:
        return d0 + 2 * np.pi * t / T, one, "Scan de tipo CIRCULAR"
    if tipo == 2:
        At = one if N == 1 else np.remainder(t / T, N) / (N - 1)
        return d0 + 2 * np.pi * t / T, At, "Scan de tipo HELICOIDAL"
    if tipo in (3, 4):
        Th = T / 2 if tipo == 3 else T
        f = St / Th / 360
        tt = np.abs(np.remainder(t, Th) - np.remainder(np.floor(t / Th), 2) * Th) if tipo == 3 else np.remainder(t, Th)
        name = "Scan SECTORIAL DE IDA Y VUELTA" if tipo == 3 else "Scan SECTORIAL DE SOLO IDA"
        return d0 - St * np.pi / 360 + 2 * np.pi * f * tt, one, name
    if tipo in (5, 6):
        Tl = T / N
        f = St / Tl / 360
        tt = np.abs(np.remainder(t, Tl) - np.remainder(np.floor(t / Tl), 2) * Tl) if tipo == 5 else np.remainder(t, Tl)
        At = np.remainder(np.floor(t / Tl), N) / N + 1 / N
        name = "Scan RASTER HORIZONTAL DE IDA Y VUELTA" if tipo == 5 else "Scan RASTER HORIZONTAL DE SOLO IDA"
        return d0 - St * np.pi / 360 + 2 * np.pi * f * tt, At, name
    if tipo == 7:
        r = St / 180
        x = r * np.cos(2 * np.pi * t / T)
        y = r * np.sin(2 * np.pi * t / T)
        z = 1.0
        a = -np.pi / 4
        y1, z1 = y * np.cos(a) - z * np.sin(a), y * np.sin(a) + z * np.cos(a)
        b = -d0
        x2, y2 = x * np.cos(b) - y1 * np.sin(b), x * np.sin(b) + y1 * np.cos(b)
        return np.arctan2(x2, y2), np.clip(z1, 0, None), "Scan de SPOT CÓNICO"
    raise ValueError(f"Tipo de scan desconocido: {tipo}")


def level_db(c: ScanCfg, Dt: np.ndarray, At: np.ndarray) -> np.ndarray:
    """Nivel recibido (dB respecto al pico) con haz parabólico en azimut (nivel_pa.m, corregido)."""
    dt = np.rad2deg(np.remainder(Dt, 2 * np.pi))
    d = np.abs((dt - c.dir_rx_deg + 180) % 360 - 180)            # separación angular 0…180º
    g = 1 - (2 / c.haz_deg) ** 2 * d ** 2
    with np.errstate(divide="ignore"):
        lv = np.where((g > 0) & (At > 0), 20 * np.log10(np.clip(g * At, 1e-12, None)), -100.0)
    return np.maximum(lv, c.suelo_db)


@dataclass
class ScanRun:
    t: np.ndarray                  # s (rejilla de la cinemática)
    Dt: np.ndarray                 # rad
    At: np.ndarray
    level: np.ndarray              # dB
    name: str
    toa_us: np.ndarray = field(default_factory=lambda: np.empty(0))
    pa_v: np.ndarray = field(default_factory=lambda: np.empty(0))
    perdidos: int = 0


def simulate(c: ScanCfg, pulses: bool = True) -> ScanRun:
    """Cinemática en la rejilla del original (10 ms) y, si ``pulses``, el tren de pulsos con la PRI."""
    t = np.arange(0.0, c.dur_s + 1e-12, 0.01)
    Dt, At, name = kinematics(c, t)
    run = ScanRun(t, Dt, At, level_db(c, Dt, At), name)
    if not pulses:
        return run
    rng = np.random.default_rng(c.semilla)
    n = int(np.floor(c.dur_s * 1e6 / c.pri_us)) + 1
    pri = c.pri_us * (1 + (c.jitter_pct / 100) * (rng.random(n) * 2 - 1)) if c.jitter_pct else np.full(n, c.pri_us)
    toa = np.concatenate(([0.0], np.cumsum(pri[:-1])))
    toa = toa[toa <= c.dur_s * 1e6]
    Dp, Ap, _ = kinematics(c, toa / 1e6)
    lv = level_db(c, Dp, Ap)
    if c.ruido_db:
        lv = lv + rng.normal(0, c.ruido_db, lv.size)
    keep = lv > c.suelo_db + 1e-9 if c.perder_bajo_suelo else np.ones(lv.size, bool)
    run.perdidos = int((~keep).sum())
    run.toa_us, run.pa_v = toa[keep], c.pa_max_v * 10 ** (lv[keep] / 20)
    return run


def to_pdw(c: ScanCfg, run: ScanRun):
    """PDWSet con los pulsos simulados (PW y PF constantes, AOA = dirección del receptor)."""
    from pulpro.core.pdw import PDWSet
    n = run.toa_us.size
    return PDWSet({"toa": run.toa_us, "pa": run.pa_v, "pw": np.full(n, c.pw_us), "pf": np.full(n, c.pf_mhz),
                   "aoa": np.full(n, c.dir_rx_deg)},
                  info={"simulador": "scan", "scan": SCAN_TIPOS[c.tipo], "periodo_s": c.periodo_s},
                  source="sintético")


@dataclass
class ClassifierRow:
    tipo: int
    periodo_ok: float
    periodo_est: float | None
    tipo_est: str
    kurtosis: float | None
    lobulos: int | None
    acierto_tipo: bool
    acierto_periodo: bool


def true_period(c: ScanCfg) -> float:
    """Periodo de repetición de la amplitud recibida: el del scan, salvo en helicoidal, que repite la
    trama cada «niveles» vueltas (cada vuelta llega con otra amplitud), y en raster bidireccional con
    un nº impar de niveles, que repite cada dos tramas."""
    if c.tipo == 0:
        return 0.0
    if c.tipo == 2 and c.niveles > 1:
        return c.periodo_s * int(c.niveles)
    if c.tipo == 5 and int(c.niveles) % 2 == 1:
        return 2 * c.periodo_s        # nº impar de barras: cada trama empieza en el sentido contrario
    return c.periodo_s


def classifier_cfg(base: ScanCfg, tp: int) -> ScanCfg:
    """Geometría con la que el tipo ``tp`` es observable: el receptor dentro del sector (y fuera del
    centro, para que ida y vuelta no queden equiespaciadas) y, en cónico, dentro del haz."""
    c = ScanCfg(**{**base.__dict__, "tipo": tp})
    if tp == 0:
        c.dir_rx_deg = c.dir_tx_deg
    elif tp in (3, 4, 5, 6):
        c.sector_deg = max(c.sector_deg, 4 * c.haz_deg)
        off = (c.dir_rx_deg - c.dir_tx_deg + 180) % 360 - 180
        if abs(off) > c.sector_deg / 2 - c.haz_deg or abs(off) < c.haz_deg:
            c.dir_rx_deg = (c.dir_tx_deg + c.sector_deg / 4) % 360
    elif tp == 7:
        c.sector_deg = min(c.sector_deg, 0.3 * c.haz_deg)
        # fuera del eje: en el eje el haz pasa dos veces por vuelta y la amplitud repite cada T/2; cerca
        # del eje (≤ 0,2 · sector) la modulación no es senoidal y la kurtosis supera el umbral de 2
        c.dir_rx_deg = (c.dir_tx_deg + 0.5 * c.sector_deg) % 360
        c.periodo_s = min(c.periodo_s, 0.05)
    c.dur_s = max(c.dur_s, 5 * true_period(c), 10.0)      # varias tramas para promediar
    return c


def test_classifier(base: ScanCfg, tipos=range(8), tol: float = 0.03) -> list[ClassifierRow]:
    """Simula cada tipo con los parámetros de ``base`` y lo pasa por scan_ae.analyze (periodo + tipo).

    La geometría se ajusta para que cada tipo sea observable (``classifier_cfg``): el cónico se simula
    con el receptor cerca del eje y un cono más estrecho que el haz, a 20 vueltas/s como mínimo (scan
    cónico de seguimiento); el resto con el receptor dentro del sector y fuera del centro.
    """
    from pulpro.analysis import scan_ae as AE
    out = []
    for tp in tipos:
        c = classifier_cfg(base, tp)
        run = simulate(c)
        pmin = 0.01 if tp == 7 else max(0.05, min(0.2, c.periodo_s / 4))
        per, typ = None, None
        if run.toa_us.size > 10:
            try:
                with np.errstate(all="ignore"):
                    _e, per, _w, typ, _x = AE.analyze(run.toa_us, run.pa_v, pmin=pmin,
                                                      pmax=max(4 * true_period(c), 1.0))
            except Exception:                                      # noqa: BLE001
                pass
        tipo_est = typ.tipo if typ is not None else ("SIN SCAN / SEGUIMIENTO" if per is None else "DESCONOCIDO")
        ok_t = tipo_est in EXPECTED[tp]
        tv = true_period(c)
        ok_p = tp == 0 or (per is not None and abs(per - tv) <= tol * tv)
        out.append(ClassifierRow(tp, tv, per, tipo_est,
                                 typ.kurtosis if typ is not None else None,
                                 typ.n_beams if typ is not None else None, ok_t, ok_p))
    return out
