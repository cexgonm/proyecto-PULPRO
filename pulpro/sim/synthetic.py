"""Generador de escenarios sintéticos de pulsos entrelazados.

Sirve para probar los algoritmos de PRI y el desentrelazado por capas con una
"verdad" conocida (a qué emisor pertenece cada pulso).
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from pulpro.core.pdw import PDWSet


@dataclass
class Emitter:
    name: str
    pri: float | list[float]          # PRI constante o secuencia de stagger (µs)
    rf: float = 9400.0                # MHz
    pw: float = 1.0                   # µs
    pa: float = 0.6                   # V
    aoa: float = 45.0                 # grados
    jitter_pct: float = 0.0           # jitter uniforme ± % del PRI
    loss: float = 0.0                 # probabilidad de perder un pulso
    t_start: float = 0.0
    t_end: float | None = None
    rf_agile: float = 0.0             # agilidad de frecuencia (± MHz, uniforme)
    scan_period: float = 0.0          # periodo de exploración, ARP (µs), para modular la amplitud
    beam_frac: float = 0.04           # anchura del lóbulo principal, en fracción del ARP
    sidelobe: float = 0.05            # nivel fuera del lóbulo principal (V)
    scan_phase: float = 0.5           # posición del máximo del lóbulo dentro del giro (0-1)
    mop: int = 1                      # 1 CW, 2 fase, 3 frecuencia (se graba como ttc = 10·mop)
    params: dict = field(default_factory=dict)


def generate(emitters: list[Emitter], duration: float, seed: int = 1,
             noise: dict | None = None, pa_min: float = 0.0) -> tuple[PDWSet, np.ndarray]:
    """Genera la captura y devuelve (PDWSet, etiquetas de emisor por pulso).

    ``pa_min`` es la sensibilidad del receptor: los pulsos de menor amplitud no se detectan. Con
    antenas que giran, solo quedan los pulsos de cada iluminación, como en una captura real.
    """
    rng = np.random.default_rng(seed)
    noise = noise or {"rf": 1.0, "pw": 0.02, "pa": 0.02, "aoa": 1.0}
    cols = {k: [] for k in ("toa", "pf", "pw", "pa", "aoa", "ttc")}
    labels = []
    for e_i, e in enumerate(emitters):
        pris = np.atleast_1d(np.asarray(e.pri, dtype=float))
        t_end = duration if e.t_end is None else min(e.t_end, duration)
        t = e.t_start + rng.uniform(0, pris[0])
        k = 0
        while t < t_end:
            if rng.random() >= e.loss:
                f = e.rf + rng.uniform(-e.rf_agile, e.rf_agile) + rng.normal(0, noise["rf"])
                w = max(0.05, e.pw + rng.normal(0, noise["pw"]))
                amp = e.pa
                if e.scan_period > 0:
                    ph = ((t - e.t_start) % e.scan_period) / e.scan_period
                    d = (ph - e.scan_phase + 0.5) % 1.0 - 0.5
                    amp = e.pa * np.exp(-(d / e.beam_frac) ** 2) + e.sidelobe
                amp = max(0.0, amp + rng.normal(0, noise["pa"]))
                az = (e.aoa + rng.normal(0, noise["aoa"])) % 360
                if amp >= pa_min:
                    cols["toa"].append(t)
                    cols["pf"].append(f)
                    cols["pw"].append(w)
                    cols["pa"].append(amp)
                    cols["aoa"].append(az)
                    cols["ttc"].append(10.0 * e.mop)
                    labels.append(e_i)
            base = pris[k % pris.size]
            t += base * (1 + rng.uniform(-1, 1) * e.jitter_pct / 100)
            k += 1
    order = np.argsort(cols["toa"])
    data = {k: np.asarray(v)[order] for k, v in cols.items()}
    info = {"Tipo": "SINTETICO", "Coment": "; ".join(f"{e.name}: PRI {e.pri}" for e in emitters)}
    return PDWSet(data=data, info=info, source="sintético"), np.asarray(labels)[order]


def demo_scenario(seed: int = 7) -> tuple[PDWSet, np.ndarray, list[Emitter]]:
    """Cuatro emisores entrelazados en 0,4 s, casi sin giro de antena: banco de pruebas del PRI."""
    ems = [
        Emitter("Vigilancia", 1000.0, rf=9410, pw=1.2, pa=0.7, aoa=40, jitter_pct=0.3, loss=0.05,
                scan_period=200000.0),
        Emitter("Seguimiento", 357.0, rf=9600, pw=0.4, pa=0.5, aoa=120, jitter_pct=0.2, loss=0.08, mop=2),
        Emitter("Stagger", [410.0, 530.0, 470.0], rf=9250, pw=0.8, pa=0.4, aoa=250, loss=0.03),
        Emitter("Ágil", 1270.0, rf=9500, pw=2.0, pa=0.3, aoa=310, jitter_pct=0.5, rf_agile=150, loss=0.1, mop=3),
    ]
    pdw, lab = generate(ems, duration=400000.0, seed=seed)
    return pdw, lab, ems


def beam_frac(deg: float) -> float:
    """Parámetro ``beam_frac`` de un lóbulo con ``deg`` grados de anchura a −3 dB."""
    return deg / 360.0 / (2 * np.sqrt(np.log(2) / 2))


def scan_scenario(seed: int = 7) -> tuple[PDWSet, np.ndarray, list[Emitter]]:
    """Escenario sintético con giro de antena en todos los radares (20 s, verdad conocida).

    Los ARP, anchuras de haz y PRI son inventados, del orden de los de la grabación real de
    demostración. El receptor solo detecta los pulsos del lóbulo principal.
    """
    s = 1e6
    ems = [
        Emitter("Vigilancia", 1000.0, rf=2950, pw=1.2, pa=0.7, aoa=40, jitter_pct=0.3, loss=0.05,
                scan_period=5.0 * s, beam_frac=beam_frac(1.5), sidelobe=0.01, scan_phase=0.15),
        Emitter("Naval", 357.0, rf=9410, pw=0.4, pa=0.5, aoa=120, jitter_pct=0.2, loss=0.08, mop=2,
                scan_period=2.5 * s, beam_frac=beam_frac(1.2), sidelobe=0.01, scan_phase=0.6),
        Emitter("Stagger", [410.0, 530.0, 470.0], rf=2840, pw=0.8, pa=0.4, aoa=250, loss=0.03,
                scan_period=6.0 * s, beam_frac=beam_frac(2.0), sidelobe=0.01, scan_phase=0.35),
        Emitter("Ágil", 1270.0, rf=9500, pw=2.0, pa=0.3, aoa=310, jitter_pct=0.5, rf_agile=150, loss=0.1, mop=3,
                scan_period=4.0 * s, beam_frac=beam_frac(3.0), sidelobe=0.01, scan_phase=0.8),
    ]
    pdw, lab = generate(ems, duration=20.0 * s, seed=seed, pa_min=0.1)
    pdw.info["Coment"] = "; ".join(f"{e.name}: PRI {e.pri} µs, ARP {e.scan_period / s:g} s" for e in ems)
    return pdw, lab, ems
