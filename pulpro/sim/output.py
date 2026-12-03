"""Escritura en streaming de los resultados de la simulación: NG-PDW, CSV, .mcm y la verdad.

* NG-PDW: registros por pulso de tamaño fijo construidos con numpy (sin bucle por pulso),
  mensajes de 256 pulsos con su CRC32 y cabecera de fichero escrita al cerrar.
* CSV: por bloques, con las mismas columnas y variantes que pulpro.io.csvexport.
* .mcm: SITRADISER no admite escritura incremental; se acumula en memoria hasta un límite
  (``MCM_MAX``) y se graba al cerrar. Para escenarios mayores, NG-PDW.
* Verdad: ``<raíz>.verdad.i16`` (índice de emisor por pulso, int16; −1 nunca) +
  ``<raíz>.espureo.u8`` y el escenario con estadísticas en ``<raíz>.escenario.json``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import struct
import time
import zlib
from typing import Callable

import numpy as np

from pulpro.io.gpf import volts_to_dbm
from pulpro.io.ngpdw import (FILE_HDR, FILE_MAGIC, MSG_CONTROL, MSG_HDR, MSG_HDR_LEN, MSG_MAGIC, MSG_PDW,
                             PROFILES, T_CORE, T_CTRL_PROFILE, T_EXT, TLV)
from pulpro.sim.engine import Block, Scenario, Simulator

MCM_MAX = 20_000_000
PER_FRAME = 256

_CORE = [("t1", "<u2"), ("l1", "<u2"), ("toa", "<u8"), ("pw", "<u4"), ("f", "<f4"), ("bw", "<f4"), ("pa", "<f4"),
         ("snr", "<f4"), ("aoa", "<f4"), ("ch", "<u2"), ("valid", "u1"), ("flags", "u1")]
_EXT = [("t2", "<u2"), ("l2", "<u2"), ("slope", "<f4"), ("ipm", "u1"), ("coh", "u1"), ("clip", "u1"),
        ("drop", "u1"), ("gps", "<u8")]
_IQ = [("t3", "<u2"), ("l3", "<u2"), ("fs", "<u4"), ("cf", "<u8"), ("fmt", "u1"), ("cmp", "u1"), ("io", "<u8"),
       ("il", "<u4"), ("t4", "<u2"), ("l4", "<u2"), ("ts", "<u8"), ("isc", "<f4"), ("asc", "<f4"), ("ifm", "<f4"),
       ("rf", "<f4"), ("ao", "<u8"), ("al", "<u4"), ("seg", "<u4"), ("kind", "u1")]
REC_A = np.dtype(_CORE)                     # 40 B
REC_B = np.dtype(_CORE + _EXT)              # 60 B
REC_S = np.dtype(_CORE + _EXT + _IQ)        # 135 B: + IQ_BURST_INFO (26) + IQ_SEGMENT (41) con sus TLV


def session_ns(sc: Scenario) -> int:
    if sc.inicio_utc:
        d = dt.datetime.fromisoformat(sc.inicio_utc.replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=dt.timezone.utc)
        return int(d.timestamp() * 1e9)
    return 0


class NgpdwStream:
    def __init__(self, path: str, t0_ns: int, profile: str = "B", esm_id: str = "PULPRO-SIM", sensor_id: int = 1,
                 signal=None):
        """signal: SignalCfg si los pulsos llevan segmento en un .ngiq (modo externo)."""
        self.path, self.t0 = path, int(t0_ns)
        self.prof = PROFILES.get(profile.upper(), 2)
        self.sig = signal
        if signal is not None and self.prof < 2:
            self.prof = 2
        self.dtype = REC_S if signal is not None else (REC_B if self.prof >= 2 else REC_A)
        self.reserved = b"\0" * 64
        self.esm = esm_id.encode("utf-8")[:31].ljust(32, b"\0")
        self.sensor = sensor_id
        self.fh = open(path, "wb")
        self.fh.write(b"\0" * FILE_HDR.size)
        self.seq = 0
        self.first = self.last = None
        self.n = 0
        self.pending = np.empty(0, self.dtype)
        self.out: list[bytes] = []

    def _message(self, mtype: int, t0: int, payload: bytes):
        hdr = bytearray(MSG_HDR.pack(MSG_MAGIC, 1, mtype, self.prof, 0, self.sensor, self.seq, t0,
                                     MSG_HDR_LEN + len(payload), 0)) + b"\0\0"
        crc = zlib.crc32(payload, zlib.crc32(bytes(hdr))) & 0xFFFFFFFF
        hdr[26:30] = struct.pack("<I", crc)
        self.out.append(bytes(hdr))
        self.out.append(payload)
        self.seq += 1

    def write(self, b: Block, seg: dict | None = None):
        n = len(b)
        if n == 0:
            return
        r = np.zeros(n, self.dtype)
        if self.sig is not None:
            from pulpro.io.ngpdw import IQ_BURST, IQ_SEG, T_IQ_BURST, T_IQ_SEG
            r["t3"], r["l3"], r["t4"], r["l4"] = T_IQ_BURST, IQ_BURST.size, T_IQ_SEG, IQ_SEG.size
            r["fs"] = int(round(self.sig.fs_mhz * 1e6))
            r["cf"] = int(round(self.sig.rf_mhz * 1e6))
            r["fmt"], r["kind"], r["rf"] = 3, 3, self.sig.rf_mhz
            for k_rec, k_seg in (("io", "io"), ("il", "il"), ("ao", "ao"), ("al", "al"), ("isc", "isc"),
                                 ("asc", "asc"), ("seg", "seg"), ("ts", "t_ns")):
                r[k_rec] = seg[k_seg]
        toa_ns = self.t0 + np.round(b.toa * 1000).astype(np.int64)
        r["t1"], r["l1"] = T_CORE, 36
        r["toa"] = toa_ns
        r["pw"] = np.clip(np.round(b.pw * 1000), 0, 2 ** 32 - 1)
        r["f"], r["bw"], r["aoa"] = b.pf, b.pbw, b.aoa
        with np.errstate(divide="ignore"):
            r["pa"] = volts_to_dbm(b.pa)
        r["snr"] = np.nan
        r["valid"] = 1
        if self.prof >= 2:
            ipm = np.where(b.mop >= 0, b.mop, 255).astype(np.uint8)
            r["t2"], r["l2"] = T_EXT, 16
            r["ipm"] = ipm
            with np.errstate(divide="ignore", invalid="ignore"):
                r["slope"] = np.where((ipm == 3) & (b.pw > 0), b.pbw / b.pw, 0.0)
        if self.first is None:
            self.first = int(toa_ns[0])
            self._message(MSG_CONTROL, self.first, TLV.pack(T_CTRL_PROFILE, 1) + bytes([self.prof]))
        self.last = int(toa_ns[-1] + r["pw"][-1])
        r = np.concatenate([self.pending, r]) if self.pending.size else r
        full = (r.size // PER_FRAME) * PER_FRAME
        for a in range(0, full, PER_FRAME):
            chunk = r[a:a + PER_FRAME]
            self._message(MSG_PDW, int(chunk["toa"][0]), chunk.tobytes())
        self.pending = r[full:]
        self.n += n
        self.fh.write(b"".join(self.out))
        self.out.clear()

    def close(self):
        if self.pending.size:
            self._message(MSG_PDW, int(self.pending["toa"][0]), self.pending.tobytes())
            self.pending = self.pending[:0]
        self.fh.write(b"".join(self.out))
        self.out.clear()
        fs = int(round(self.sig.fs_mhz * 1e6)) if self.sig is not None else 0
        hdr = FILE_HDR.pack(FILE_MAGIC, 1, self.t0 or (self.first or 0), self.last or 0, self.esm, 0.0, 0.0, 0.0,
                            fs, 0, 0, 0, 0, 0, 0, self.reserved, 0)
        hdr = hdr[:-4] + struct.pack("<I", zlib.crc32(hdr[:-4]) & 0xFFFFFFFF)
        self.fh.seek(0)
        self.fh.write(hdr)
        self.fh.close()


class CsvStream:
    COLS = ("Nº pulso", "PA (V)", "PW (µs)", "PF (MHz)", "TOA (µs)", "DTOA (µs)", "AOA (º)", "MOP", "PBW (MHz)",
            "Emisor (verdad)")

    def __init__(self, path: str, names: list[str], variant: str = "es"):
        self.sep, self.dec = (";", ",") if variant == "es" else (",", ".")
        self.fh = open(path, "w", encoding="utf-8-sig", newline="")
        self.fh.write(self.sep.join(self.COLS) + "\n")
        self.names = names
        self.n = 0
        self.prev = None

    def write(self, b: Block):
        n = len(b)
        if n == 0:
            return
        d = np.diff(b.toa, prepend=b.toa[0] if self.prev is None else self.prev)
        if self.prev is None and n > 1:
            d[0] = d[1]
        self.prev = b.toa[-1]
        num = np.column_stack([np.arange(self.n + 1, self.n + n + 1), b.pa, b.pw, b.pf, b.toa, d, b.aoa, b.mop,
                               b.pbw])
        fmt = ["%d", "%.6g", "%.4f", "%.4f", "%.4f", "%.4f", "%.3f", "%d", "%.3f"]
        lines = []
        for row, e in zip(num, b.emisor):
            s = self.sep.join(f % v for f, v in zip(fmt, row))
            if self.dec != ".":
                s = s.replace(".", self.dec)
            lines.append(s + self.sep + self.names[int(e)])
        self.fh.write("\n".join(lines) + "\n")
        self.n += n

    def close(self):
        self.fh.close()


class McmCollector:
    def __init__(self, path: str, info: dict):
        self.path, self.info = path, info
        self.parts: list[Block] = []
        self.n = 0

    def write(self, b: Block):
        self.n += len(b)
        if self.n > MCM_MAX:
            raise MemoryError(f"El .mcm de SITRADISER no admite escritura por bloques y el escenario pasa de "
                              f"{MCM_MAX:,} pulsos: use NG-PDW".replace(",", "."))
        self.parts.append(b)

    def close(self):
        from pulpro.core.pdw import PDWSet
        from pulpro.io.mcm import write_mcm
        if not self.parts:
            return
        cat = lambda k: np.concatenate([getattr(p, k) for p in self.parts])
        data = {k: cat(k) for k in ("toa", "pa", "pw", "pf", "aoa", "mop", "pbw")}
        write_mcm(self.path, PDWSet(data=data, info=self.info))


class TruthWriter:
    def __init__(self, base: str):
        self.p_e, self.p_s = base + ".verdad.i16", base + ".espureo.u8"
        self.fe, self.fs = open(self.p_e, "wb"), open(self.p_s, "wb")

    def write(self, b: Block):
        self.fe.write(b.emisor.astype("<i2").tobytes())
        self.fs.write(b.espureo.astype(np.uint8).tobytes())

    def close(self):
        self.fe.close()
        self.fs.close()


def truth_for(path: str) -> tuple[dict, np.ndarray, np.ndarray] | None:
    """(escenario, emisor por pulso, espúreo por pulso) de un fichero simulado, si existe la verdad."""
    if path.lower().endswith(".sii") and os.path.isfile(path):
        from pulpro.io.sii import truth_sii
        return truth_sii(path)
    base = os.path.splitext(path)[0]
    js = base + ".escenario.json"
    if not os.path.isfile(js):
        return None
    with open(js, encoding="utf-8") as fh:
        meta = json.load(fh)
    e = np.fromfile(base + ".verdad.i16", "<i2") if os.path.isfile(base + ".verdad.i16") else None
    s = np.fromfile(base + ".espureo.u8", np.uint8).astype(bool) if os.path.isfile(base + ".espureo.u8") else None
    if e is None:
        return None
    return meta, e, s


def _to_internal(paths: dict) -> dict:
    """Modo interno: se reescribe el NG-PDW con la señal dentro y se borra el .ngiq temporal."""
    from pulpro.io.formats import read_pulses
    from pulpro.io.ngpdw import write_ngpdw
    from pulpro.io.signal import SignalFile
    ng, iq = paths["ngpdw"], paths["ngiq"]
    pdw = read_pulses(ng)
    sig = SignalFile(iq)
    tmp = ng + ".tmp"
    write_ngpdw(tmp, pdw, signal=sig, signal_mode="interno", esm_id="PULPRO-SIM")
    os.replace(tmp, ng)
    os.remove(iq)
    return {k: v for k, v in paths.items() if k != "ngiq"}


def run(sc: Scenario, base: str, formats=("ngpdw",), profile: str = "B", csv_variant: str = "es",
        progress: Callable[[float, dict], bool] | None = None, block_pulses: int = 2_000_000) -> dict:
    """Simula el escenario y graba ``base`` + extensión por formato. Devuelve el resumen.

    progress(fracción, estadísticas) puede devolver True para abortar.
    """
    base = os.path.splitext(base)[0]
    sim = Simulator(sc, block_pulses)
    names = [e.nombre for e in sc.emisores]
    t0 = session_ns(sc)
    outs, paths = [], {}
    synth = None
    sigcfg = None
    if sc.senal and sc.senal.get("activo"):
        from pulpro.io.ngpdw import EXT_MARK, NGIQ_EXT
        from pulpro.sim.signal import NgiqStream, SignalCfg, SignalSynth
        sigcfg = SignalCfg(**sc.senal)
        err = sigcfg.validate()
        if err:
            raise ValueError("; ".join(err))
        if "ngpdw" not in formats:
            formats = tuple(formats) + ("ngpdw",)
    if "ngpdw" in formats:
        paths["ngpdw"] = base + ".ngpdw"
        ng = NgpdwStream(paths["ngpdw"], t0, profile, signal=sigcfg)
        outs.append(ng)
        if sigcfg is not None:
            paths["ngiq"] = base + NGIQ_EXT
            iq = NgiqStream(paths["ngiq"], sigcfg, t0, os.path.basename(paths["ngpdw"]))
            synth = SignalSynth(sigcfg, sc.emisores, iq, t0, sc.semilla)
            name = os.path.basename(paths["ngiq"]).encode("utf-8")[:48]
            ng.reserved = (EXT_MARK + bytes([3, 1 if sigcfg.am else 0]) + name).ljust(64, b"\0")
    if "csv" in formats:
        paths["csv"] = base + ".csv"
        outs.append(CsvStream(paths["csv"], names, csv_variant))
    if "mcm" in formats:
        paths["mcm"] = base + ".mcm"
        info = {"Tipo": "SIMULADOR PULPRO", "name": os.path.basename(paths["mcm"]), "escenario": sc.nombre}
        if sc.inicio_utc:
            d = dt.datetime.fromisoformat(sc.inicio_utc.replace("Z", "+00:00"))
            info.update(Fecha=d.strftime("%d/%m/%Y"), Hora=d.strftime("%H:%M:%S"))
        outs.append(McmCollector(paths["mcm"], info))
    truth = TruthWriter(base)
    outs.append(truth)
    t_start = time.perf_counter()
    aborted = False
    try:
        def emit(b, seg):
            for o in outs:
                if isinstance(o, NgpdwStream):
                    o.write(b, seg)
                else:
                    o.write(b)

        for b in sim.blocks():
            frac = min(1.0, b.toa[-1] / sim.dur_us)
            seg = None
            if synth is not None:
                b, seg = synth.process(b)
            emit(b, seg)
            if progress and progress(frac, dict(sim.stats, **(synth.stats if synth else {}))):
                aborted = True
                break
        if synth is not None:
            b, seg = synth.flush()
            if b is not None and len(b):
                emit(b, seg)
    finally:
        for o in outs:
            o.close()
        if synth is not None:
            synth.out.close()
    secs = time.perf_counter() - t_start
    if synth is not None and sigcfg.modo == "interno":
        paths = _to_internal(paths)
    summary = dict(sim.stats, **(synth.stats if synth else {}), segundos=round(secs, 2), abortado=aborted,
                   ficheros=paths,
                   pulsos_por_emisor={names[i]: int(c) for i, c in
                                      zip(*np.unique(np.fromfile(truth.p_e, "<i2"), return_counts=True))})
    meta = {"escenario": sc.to_dict(), "resumen": summary, "verdad": os.path.basename(truth.p_e),
            "espureos": os.path.basename(truth.p_s), "emisores": names}
    with open(base + ".escenario.json", "w", encoding="utf-8") as fh:
        json.dump(meta, fh, ensure_ascii=False, indent=2)
    return summary
