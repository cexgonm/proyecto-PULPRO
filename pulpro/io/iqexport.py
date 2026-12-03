"""Exportación de señal I/Q continua para generadores y otras herramientas (fase 3c).

Sustituye a genwav (WAV I/Q a partir de un .sii), SimuladorAgilent (datos para el Agilent
N5110A) y wav2winIQSim de SITRADISER. Toma la señal segmentada de cualquier captura que lea
PULPRO (NG-PDW + .ngiq, LeCroy, Tektronix, PDA) y reconstruye la línea de tiempo continua:
cada segmento en su instante, con ceros o ruido en los huecos. Formatos:

==========  ==========================================================================
WAV         Estéreo int16 (canal 1 = I, canal 2 = Q) a la frecuencia de muestreo. Más
            de 4 GB: RF64 (EBU Tech 3306), como permite el estándar.
SigMF       ``.sigmf-data`` (ci16_le) + ``.sigmf-meta`` (JSON, SigMF 1.0): muestreo,
            RF, fecha y una anotación por pulso (TOA, PW, PF y emisor si se conoce).
Binario     I/Q int16 entrelazados sin cabecera, little o big-endian (los generadores
            Keysight/Agilent leen big-endian), con un ``.txt`` con los parámetros.
R&S .wv     Formato de forma de onda de Rohde & Schwarz (SMU/SMW/SMBV): etiquetas
            ``{TYPE}``, ``{CLOCK}``, ``{SAMPLES}`` y bloque ``{WAVEFORM}`` int16 LE.
==========  ==========================================================================

La muestra compleja es I + jQ (convenio de NG-PDW). Las capturas solo-I (LeCroy .li, PDA)
pasan a señal analítica; la FI real se baja a 0 Hz con su FI. La escala por defecto lleva
el máximo de la señal exportada a −1 dBFS.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import struct
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
from scipy.signal import hilbert

FORMATS = {"wav": "WAV estéreo I/Q (RF64 si pasa de 4 GB)", "sigmf": "SigMF (.sigmf-data + .sigmf-meta)",
           "bin_le": "Binario I/Q int16 little-endian", "bin_be": "Binario I/Q int16 big-endian (Keysight)",
           "wv": "Rohde & Schwarz .wv"}
WAV_LIMIT = 0xFFFFFFFF       # por encima, RF64
EXT = {"wav": ".wav", "sigmf": ".sigmf-data", "bin_le": ".iq", "bin_be": ".iq", "wv": ".wv"}


def complex_segment(sig, k: int) -> np.ndarray:
    """Muestras complejas (I + jQ, 0 Hz) del segmento k de una captura (pulpro.io.signal.SignalFile)."""
    if sig.has("I") and sig.has("Q"):
        i, q = sig.read("I", k), sig.read("Q", k)
        return (i + 1j * q) if sig.fmt == "NG-PDW" else (i - 1j * q)    # Tektronix usa I − jQ
    if sig.has("I"):
        x = sig.read("I", k)
        return hilbert(x - x.mean())
    if sig.has("i16"):
        c = sig.channels["i16"]
        fi = float(c.header.get("if_mhz") or 160.0) if c.fmt == "ng" else 160.0
        x = sig.read("i16", k)
        return hilbert(x - x.mean()) * np.exp(-2j * np.pi * fi * np.arange(x.size) / c.Fm)
    if sig.has("AM"):
        return sig.read("AM", k).astype(complex)
    raise ValueError("La captura no tiene I/Q ni AM")


@dataclass
class Annotation:
    toa_us: float
    pw_us: float
    pf_mhz: float
    label: str = ""


@dataclass
class ExportPlan:
    segments: list                         # nº de segmento (1…) en orden de tiempo
    t_start_us: float
    n_samples: int
    fs_mhz: float
    rf_mhz: float | None
    annotations: list = field(default_factory=list)

    @property
    def bytes_iq(self) -> int:
        return self.n_samples * 4


def plan(sig, toa: np.ndarray | None = None, pw: np.ndarray | None = None, pf: np.ndarray | None = None,
         labels: list | None = None, t_range: tuple | None = None) -> ExportPlan:
    """Segmentos a exportar: los que contienen alguno de los pulsos dados (todos si no se dan),
    dentro del intervalo de tiempo (µs) si se da."""
    te = sig.te()
    dur = sig.LSeg / sig.Fm
    if toa is not None and len(toa):
        seg = np.array([sig.segment_of(t) for t in toa])
        inside = (toa >= te[seg - 1]) & (toa < te[seg - 1] + dur)        # pulsos con señal grabada
        segs = [int(k) for k in np.unique(seg[inside])]
    else:
        segs = list(range(1, sig.NSeg + 1))
    if t_range is not None:
        a, b = t_range
        segs = [k for k in segs if te[k - 1] + dur > a and te[k - 1] < b]
    if not segs:
        raise ValueError("No hay segmentos de señal que exportar en esa selección o intervalo")
    segs.sort(key=lambda k: te[k - 1])
    t0 = te[segs[0] - 1]
    t1 = max(te[k - 1] for k in segs) + dur
    n = int(round((t1 - t0) * sig.Fm))
    ann = []
    if toa is not None:
        for i, t in enumerate(toa):
            if t0 <= t < t1:
                ann.append(Annotation(float(t), float(pw[i]) if pw is not None else 0.0,
                                      float(pf[i]) if pf is not None else float("nan"),
                                      labels[i] if labels else ""))
    return ExportPlan(segs, float(t0), n, float(sig.Fm), sig.RF, ann)


# ======================================================================== escritores
class _Writer:
    def __init__(self, path: str, p: ExportPlan, meta: dict):
        self.path, self.p, self.meta = path, p, meta
        self.fh = open(path, "wb")

    def samples(self, iq16: np.ndarray):       # int16 entrelazado I, Q
        self.fh.write(iq16.astype("<i2").tobytes())

    def close(self):
        self.fh.close()


class WavWriter(_Writer):
    """WAV PCM 16 bits, 2 canales. Si los datos pasan de 4 GB se escribe RF64 (con ds64)."""

    def __init__(self, path, p, meta):
        super().__init__(path, p, meta)
        data = p.n_samples * 4
        self.rf64 = data + 36 + 36 > WAV_LIMIT
        fs = int(round(p.fs_mhz * 1e6))
        fmt = struct.pack("<4sIHHIIHH", b"fmt ", 16, 1, 2, fs, fs * 4, 4, 16)
        if self.rf64:
            ds64 = struct.pack("<4sIQQQI", b"ds64", 28, data + 36 + 36, data, p.n_samples, 0)
            self.fh.write(struct.pack("<4sI4s", b"RF64", 0xFFFFFFFF, b"WAVE") + ds64 + fmt
                          + struct.pack("<4sI", b"data", 0xFFFFFFFF))
        else:
            self.fh.write(struct.pack("<4sI4s", b"RIFF", 36 + data, b"WAVE") + fmt + struct.pack("<4sI", b"data", data))


class BinWriter(_Writer):
    def __init__(self, path, p, meta, big: bool):
        super().__init__(path, p, meta)
        self.big = big

    def samples(self, iq16):
        self.fh.write(iq16.astype(">i2" if self.big else "<i2").tobytes())

    def close(self):
        super().close()
        with open(os.path.splitext(self.path)[0] + "_parametros.txt", "w", encoding="utf-8") as fh:
            fh.write(f"Formato: I/Q int16 entrelazados (I, Q, I, Q…), {'big' if self.big else 'little'}-endian\n")
            fh.write(f"Muestras complejas: {self.p.n_samples}\nMuestreo: {self.p.fs_mhz * 1e6:.0f} Hz\n")
            if self.p.rf_mhz:
                fh.write(f"RF de sintonía: {self.p.rf_mhz * 1e6:.0f} Hz\n")
            fh.write(f"Escala: 32767 = {self.meta['fondo_escala']:.6g} V\n")


class WvWriter(_Writer):
    """Rohde & Schwarz .wv: etiquetas de texto y bloque binario int16 LE."""

    def __init__(self, path, p, meta):
        super().__init__(path, p, meta)
        fs = p.fs_mhz * 1e6
        peak = meta.get("pico_dbfs", -1.0)
        rms = meta.get("rms_dbfs", peak)
        rms = peak if not np.isfinite(rms) else rms
        head = (f"{{TYPE: SMU-WV,0}}{{COMMENT: PULPRO {meta.get('origen', '')}}}"
                f"{{DATE: {dt.datetime.now().strftime('%Y-%m-%d;%H:%M:%S')}}}"
                f"{{LEVEL OFFS: {-rms:.4f},{-peak:.4f}}}{{CLOCK: {fs:.0f}}}{{SAMPLES: {p.n_samples}}}"
                f"{{WAVEFORM-{p.n_samples * 4 + 1}: #")
        self.fh.write(head.encode("ascii"))

    def close(self):
        self.fh.write(b"}")
        super().close()


class SigmfWriter(_Writer):
    def close(self):
        super().close()
        p, m = self.p, self.meta
        g = {"core:datatype": "ci16_le", "core:sample_rate": p.fs_mhz * 1e6, "core:version": "1.0.0",
             "core:author": "PULPRO", "core:recorder": "PULPRO",
             "core:description": f"Señal exportada de {m.get('origen', '')}. 32767 = {m['fondo_escala']:.6g} V",
             "core:num_channels": 1}
        cap = {"core:sample_start": 0}
        if p.rf_mhz:
            cap["core:frequency"] = p.rf_mhz * 1e6
        if m.get("inicio_ns"):
            t = dt.datetime.fromtimestamp((m["inicio_ns"] + p.t_start_us * 1000) / 1e9, dt.timezone.utc)
            cap["core:datetime"] = t.strftime("%Y-%m-%dT%H:%M:%S.%f") + "Z"
        ann = []
        for a in p.annotations:
            d = {"core:sample_start": int(round((a.toa_us - p.t_start_us) * p.fs_mhz)),
                 "core:sample_count": max(1, int(round(a.pw_us * p.fs_mhz))),
                 "core:label": a.label or "pulso", "core:comment": f"TOA {a.toa_us:.3f} µs · PW {a.pw_us:.3f} µs"}
            if np.isfinite(a.pf_mhz):
                d["pulpro:pf_hz"] = a.pf_mhz * 1e6
            ann.append(d)
        meta = {"global": g, "captures": [cap], "annotations": ann}
        with open(self.path[:-len(".sigmf-data")] + ".sigmf-meta", "w", encoding="utf-8") as fh:
            json.dump(meta, fh, ensure_ascii=False, indent=1)


def export_iq(sig, path: str, fmt: str, p: ExportPlan, gap: str = "ceros", scale: float | None = None,
              meta: dict | None = None, progress: Callable[[float], bool] | None = None) -> dict:
    """Escribe la línea de tiempo continua de los segmentos del plan. Devuelve un resumen.

    gap: "ceros" o "ruido" (ruido gaussiano con el nivel medido en el pretrigger de los segmentos).
    scale: voltios que corresponden a 32767; None = el máximo de la señal a −1 dBFS.
    """
    meta = dict(meta or {})
    if fmt not in FORMATS:
        raise ValueError(f"Formato desconocido: {fmt}")
    if fmt == "sigmf" and not path.endswith(".sigmf-data"):
        path = os.path.splitext(path)[0] + ".sigmf-data"
    elif fmt != "sigmf" and not os.path.splitext(path)[1]:
        path += EXT[fmt]
    te = sig.te()
    # pasada 1: nivel de pico y de ruido
    peak, noise, energy = 0.0, [], 0.0
    for j, k in enumerate(p.segments):
        s = complex_segment(sig, k)
        peak = max(peak, float(np.max(np.abs(s))) if s.size else 0.0)
        energy += float(np.sum(np.abs(s) ** 2))
        if j < 200:
            noise.append(float(np.median(np.abs(s[:max(8, s.size // 20)]))) / np.sqrt(np.log(4)))
        if progress and j % 50 == 0 and progress(0.3 * j / len(p.segments)):
            raise InterruptedError("Exportación cancelada")
    fs_v = scale or (peak / 10 ** (-1 / 20) if peak > 0 else 1.0)
    k16 = 32767 / fs_v
    sigma = float(np.median(noise)) if noise else 0.0
    rms = np.sqrt(energy / max(p.n_samples, 1))
    meta.update(fondo_escala=fs_v, pico_dbfs=20 * np.log10(peak / fs_v) if peak > 0 else -np.inf,
                rms_dbfs=20 * np.log10(rms / fs_v) if rms > 0 else -np.inf)
    w = {"wav": WavWriter, "sigmf": SigmfWriter, "wv": WvWriter}.get(fmt)
    writer = w(path, p, meta) if w else BinWriter(path, p, meta, big=fmt == "bin_be")
    rng = np.random.default_rng(7)
    pos = 0
    chunk = 1 << 20

    def put(z: np.ndarray):
        x = np.empty(z.size * 2)
        x[0::2], x[1::2] = z.real, z.imag
        writer.samples(np.clip(np.round(x * k16), -32768, 32767))

    def fill(n: int):
        nonlocal pos
        while n > 0:
            m = min(n, chunk)
            if gap == "ruido" and sigma > 0:
                put((sigma / np.sqrt(2)) * (rng.standard_normal(m) + 1j * rng.standard_normal(m)))
            else:
                writer.samples(np.zeros(2 * m))
            pos += m
            n -= m

    try:
        for j, k in enumerate(p.segments):
            s0 = int(round((te[k - 1] - p.t_start_us) * p.fs_mhz))
            s = complex_segment(sig, k)
            if s0 > pos:
                fill(s0 - pos)
            elif s0 < pos:                                  # segmentos solapados: se conserva el anterior
                s = s[pos - s0:]
            s = s[:max(0, p.n_samples - pos)]
            if s.size:
                put(s)
                pos += s.size
            if progress and j % 50 == 0 and progress(0.3 + 0.7 * j / len(p.segments)):
                raise InterruptedError("Exportación cancelada")
        if pos < p.n_samples:
            fill(p.n_samples - pos)
    finally:
        writer.close()
    return {"fichero": path, "muestras": p.n_samples, "segmentos": len(p.segments),
            "duracion_ms": p.n_samples / p.fs_mhz / 1000, "bytes": os.path.getsize(path),
            "fondo_escala_v": fs_v, "pico_dbfs": meta["pico_dbfs"], "anotaciones": len(p.annotations)}
