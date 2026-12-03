"""Simulador de onda continua: port de SITRADISER/simcw (scw_gen_senal_bb.m, scw_gen_senal_rf.m).

Moduladora en banda base (``bb``) y modulación de la portadora (``mod``):

======================  =====================================================================
Moduladora              0 tono (seno) · 1 rampa (diente de sierra) · 2 triángulo ·
                        3 multinivel (un nivel aleatorio por periodo) · 4 ruido
Modulación              USB, LSB, AM (índice 0–1), FM (desviación de pico en Hz), PM (desviación
                        de fase en rad), ninguna (la moduladora tal cual)
======================  =====================================================================

FM con rampa o triángulo es una FMCW (lineal en diente de sierra o triangular); multinivel con
FM es una FSK. La salida es I/Q compleja (``fi_hz`` = 0, frecuencias respecto a la RF) o, como
el .cnt original, señal real con la portadora en la FI.

Mejoras sobre simcw: se genera por bloques con continuidad de fase (duración sin límite de
memoria), PM usa la desviación indicada (el original fijaba 2π), la semilla hace la señal
reproducible y se escribe en SigMF, WAV o .cnt.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.signal import lfilter

BB = {0: "Tono", 1: "Rampa (diente de sierra)", 2: "Triángulo", 3: "Multinivel", 4: "Ruido"}
MODS = {"USB": "Banda lateral superior", "LSB": "Banda lateral inferior", "AM": "AM", "FM": "FM (FMCW, FSK)",
        "PM": "PM", "--": "Sin modulación de portadora"}


@dataclass
class CwCfg:
    fs_hz: float = 1e6
    duracion_s: float = 1.0
    rf_hz: float = 9.4e9                 # RF de la portadora
    portadora_hz: float = 100e3          # dónde cae la portadora en la señal digital (I/Q: respecto al
                                         # centro; real: la FI)
    salida: str = "iq"                   # "iq" compleja o "fi" real (como el .cnt)
    bb: int = 0
    f_bb_hz: float = 1e3
    niveles: int = 4
    mod: str = "FM"
    indice: float = 50e3                 # AM: 0–1 · FM: desviación de pico (Hz) · PM: rad
    snr_db: float = 30.0
    semilla: int = 1

    def validate(self) -> list[str]:
        e = []
        if self.fs_hz <= 0 or self.duracion_s <= 0:
            e.append("La frecuencia de muestreo y la duración deben ser positivas")
        if self.mod == "AM" and not 0 <= self.indice <= 1:
            e.append("En AM el índice de modulación debe estar entre 0 y 1")
        if self.mod == "FM":
            lo, hi = self.portadora_hz - self.indice, self.portadora_hz + self.indice
            ok = (-self.fs_hz / 2 < lo and hi < self.fs_hz / 2) if self.salida == "iq" else (0 < lo and hi < self.fs_hz / 2)
            if not ok:
                e.append("En FM la portadora ± la desviación no cabe en la banda de muestreo")
        if self.salida == "fi" and not 0 < self.portadora_hz < self.fs_hz / 2:
            e.append("Con salida real la portadora (FI) debe estar entre 0 y Fs/2")
        return e


def _hilbert_fir(n: int = 55) -> np.ndarray:
    """FIR de Hilbert con ventana de Hamming (thilbert.m), para trabajar por bloques."""
    k = np.arange(1, n // 2 + 1)
    h = 2 * np.sin(np.pi * k / 2) ** 2 / (np.pi * k)
    h = np.concatenate([-h[::-1], [0.0], h])
    return h * np.hamming(h.size)


class CwGenerator:
    """Genera la señal por bloques con fase, nivel y filtros continuos entre bloques."""

    def __init__(self, c: CwCfg):
        self.c = c
        self.rng = np.random.default_rng(c.semilla)
        self.n = 0
        self.phase_int = 0.0                     # integral de la moduladora (FM)
        self.level_k, self.level = -1, 0.0       # multinivel
        self.levels: list[tuple[int, float]] = []   # (periodo, nivel) sorteados: verdad NG-CDW
        self.h = _hilbert_fir(55)
        self.zi = np.zeros(self.h.size - 1)
        self.dbuf = np.zeros(self.h.size // 2)   # retardo de la parte real (el del FIR de Hilbert)
        self.total = int(round(c.fs_hz * c.duracion_s))

    def _bb(self, t: np.ndarray, k: np.ndarray) -> np.ndarray:
        c, f0 = self.c, self.c.f_bb_hz
        if c.bb == 0:
            return np.sin(2 * np.pi * f0 * t)
        if c.bb == 1:
            return np.mod(2 * f0 * t, 2) - 1
        if c.bb == 2:
            return 2 * np.abs(np.mod(2 * f0 * t, 2) - 1) - 1
        if c.bb == 3:                                          # un nivel aleatorio por periodo de la rampa
            per = np.floor(f0 * t).astype(np.int64)
            if c.niveles <= 1:
                return np.ones(t.size)
            out = np.empty(t.size)
            u, first = np.unique(per, return_index=True)
            for p, a, b in zip(u, first, list(first[1:]) + [t.size]):
                if p != self.level_k:
                    self.level_k = int(p)
                    self.level = np.floor(self.rng.random() * c.niveles) / c.niveles
                    self.levels.append((self.level_k, float(self.level)))
                out[a:b] = self.level
            return out
        return 0.25 * self.rng.standard_normal(t.size)

    def block(self, m: int) -> np.ndarray:
        c = self.c
        m = min(m, self.total - self.n)
        if m <= 0:
            return np.empty(0, complex)
        k = np.arange(self.n, self.n + m)
        t = k / c.fs_hz
        s = self._bb(t, k)
        w = 2 * np.pi * c.portadora_hz * t
        if c.mod == "AM":
            z = (1 + c.indice * s) * np.exp(1j * w)
        elif c.mod == "FM":
            integ = self.phase_int + np.cumsum(s)
            self.phase_int = float(integ[-1])
            z = np.exp(1j * (w + 2 * np.pi * c.indice / c.fs_hz * integ))
        elif c.mod == "PM":
            z = np.exp(1j * (w + c.indice * s))
        elif c.mod in ("USB", "LSB"):
            hq, self.zi = lfilter(self.h, 1, s, zi=self.zi)
            sd = np.concatenate([self.dbuf, s])
            self.dbuf = sd[-self.dbuf.size:]
            a = sd[:m] + 1j * hq                                # señal analítica (I retrasada como el FIR)
            z = (a if c.mod == "USB" else np.conj(a)) * np.exp(1j * w)
        else:
            z = s.astype(complex)
        p = np.mean(np.abs(z) ** 2) if c.mod not in ("AM",) else 1.0
        sig = np.sqrt(p * 10 ** (-c.snr_db / 10) / 2)
        z = z + sig * (self.rng.standard_normal(m) + 1j * self.rng.standard_normal(m))
        self.n += m
        return z if c.salida == "iq" else np.real(z) * np.sqrt(2)


TRUTH_TYPES = {0: 3, 1: 1, 2: 2, 3: 4}           # moduladora con FM → waveform_type NG-CDW
MAX_TRUTH = 2_000_000


def has_cdw_truth(c: CwCfg) -> bool:
    """Hay verdad NG-CDW (un evento por chirp) para FM con tono, rampa, triángulo o multinivel."""
    return c.mod == "FM" and c.bb in TRUTH_TYPES and c.f_bb_hz > 0


def truth_cdw(c: CwCfg, levels: list[tuple[int, float]] | None = None, signal_file: str = ""):
    """Eventos NG-CDW exactos de la simulación (``pulpro.io.ngcdw.CDWSet``) o None si no aplica.

    La frecuencia instantánea es portadora + desviación · moduladora, en RF:
    rf_hz + desviación · moduladora. Los eventos son:
    * rampa: un chirp por periodo (−1 → +1);
    * triángulo: un chirp por semiperiodo, empezando en +1 hacia −1;
    * tono: un evento entre cada dos extremos de la senoide;
    * multinivel: un escalón por nivel; se unen los periodos consecutivos con el mismo nivel.
    Solo se cuentan los eventos completos dentro de la duración.
    """
    if not has_cdw_truth(c):
        return None
    from pulpro.io.ngcdw import CDWSet
    f0, dev, T = c.f_bb_hz, c.indice, c.duracion_s
    wf = TRUTH_TYPES[c.bb]
    if c.bb == 1:
        n = int(np.floor(T * f0 + 1e-9))
        t0, dur = np.arange(n) / f0, np.full(n, 1 / f0)
        fs_, fe = np.full(n, -dev), np.full(n, dev)
    elif c.bb == 2:
        n = int(np.floor(2 * T * f0 + 1e-9))
        t0, dur = np.arange(n) / (2 * f0), np.full(n, 1 / (2 * f0))
        sg = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        fs_, fe = sg * dev, -sg * dev
    elif c.bb == 0:
        k = np.arange(int(np.floor(2 * T * f0 - 0.5 + 1e-9)))
        t0 = (0.25 + k / 2) / f0
        n = t0.size
        dur = np.full(n, 1 / (2 * f0))
        sg = np.where(k % 2 == 0, 1.0, -1.0)
        fs_, fe = sg * dev, -sg * dev
    else:
        if not levels:
            return None
        per = np.array([p for p, _ in levels])
        lv = np.array([v for _, v in levels])
        ch = np.concatenate([[True], lv[1:] != lv[:-1]])          # periodos con el mismo nivel: un escalón
        starts = per[ch]
        ends = np.concatenate([starts[1:], [per[-1] + 1]])
        t0, dur = starts / f0, (ends - starts) / f0
        full = t0 + dur <= T + 1e-12
        t0, dur, lvl = t0[full], dur[full], lv[ch][full]
        fs_ = fe = (lvl * dev)
        n = t0.size
    if n == 0 or n > MAX_TRUTH:
        return None
    slope = (fe - fs_) / dur / 1e12                               # MHz/µs
    rows = dict(toa_ns=np.round(t0 * 1e9).astype(np.int64), dur_ns=dur * 1e9, f_start=(c.rf_hz + fs_) / 1e6,
                f_stop=(c.rf_hz + fe) / 1e6, bw=np.abs(fe - fs_) / 1e6, slope=slope, slope_dev=np.zeros(n),
                waveform=np.full(n, wf), submod=np.zeros(n, int), snr_db=np.full(n, c.snr_db),
                burst_id=np.zeros(n, int), chirp_id=np.arange(n))
    s = CDWSet.from_rows([{k: v[i] for k, v in rows.items()} for i in range(n)],
                         meta={"signal_file": signal_file, "signal_fs_hz": c.fs_hz, "signal_t0_ns": 0,
                               "simulacion": f"{BB[c.bb]} {c.f_bb_hz:g} Hz, FM {c.indice:g} Hz"},
                         info={"Tipo": "NG-CDW (verdad de simulación)"})
    return s


def simulate(c: CwCfg, path: str, progress=None, block: int = 1 << 20, truth: bool = False) -> dict:
    """Genera la señal y la graba (.sigmf-data/.sigmf-meta, .wav o .cnt según la extensión).

    truth: graba además la verdad NG-CDW en ``<raíz>_verdad.ngcdw`` si la modulación la tiene."""
    from pulpro.io.continuous import ContinuousWriter
    err = c.validate()
    if err:
        raise ValueError("; ".join(err))
    g = CwGenerator(c)
    peak = 1 + (c.indice if c.mod == "AM" else 0.0)
    fsc = peak * 1.5 * (np.sqrt(2) if c.salida == "fi" else 1.0)
    # La portadora queda en RF en los dos casos: RF − FI + f con f la posición de la portadora
    if c.salida == "fi":
        rf, if_ = c.rf_hz, c.portadora_hz
    else:
        rf, if_ = c.rf_hz - c.portadora_hz, 0.0
    w = ContinuousWriter(path, g.total, c.fs_hz, rf, if_,
                         complex_=c.salida == "iq", full_scale=fsc,
                         description=f"PULPRO simulador CW: {BB[c.bb]} {c.f_bb_hz:g} Hz, {c.mod} {c.indice:g}")
    try:
        while g.n < g.total:
            w.write(g.block(block))
            if progress and progress(g.n / g.total):
                break
    finally:
        w.close()
    out = {"fichero": w.path, "muestras": g.n, "segundos": g.n / c.fs_hz}
    if truth and g.n >= g.total:
        import os
        import re
        from pulpro.io.ngcdw import write_ngcdw
        ver = truth_cdw(c, g.levels, os.path.basename(w.path))
        if ver is not None:
            base = re.sub(r"(\.sigmf-data|\.wav|\.cnt)$", "", w.path, flags=re.I)
            out["verdad"] = write_ngcdw(base + "_verdad.ngcdw", ver, "B")
            out["eventos_verdad"] = len(ver)
    return out
