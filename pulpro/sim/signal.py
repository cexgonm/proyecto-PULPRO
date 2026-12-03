"""Simulación de señal (fase 3b): grabación segmentada I/Q y AM como la de la FPGA.

Sustituye al simulador interpulso-intrapulso de SITRADISER (siminterintra), que no grababa
muestras: guardaba los parámetros en un .sii y regeneraba cada pulso al leerlo. Aquí se
produce lo mismo que grabará el equipo real (ver la especificación de captura para FPGA):

* el primer pulso dispara un segmento de ``seg_us`` con ``pre_us`` de pretrigger;
* los pulsos que caen dentro del segmento abierto comparten grabación (también los de otros
  emisores, que se suman: solapes reales);
* cada segmento lleva el ruido del receptor (``ruido_dbm`` en la banda de muestreo);
* cada pulso es la modulación de su emisor (pulpro.sim.intra) con su amplitud, su
  frecuencia respecto a la RF de sintonía y una fase inicial aleatoria;
* los pulsos fuera de la banda de muestreo (|PF − RF| > 0,45·fs) no aparecen en la señal.

Las muestras son I + jQ en int16 (tipo 3), con una escala por segmento, y la AM es la
envolvente |I + jQ| si se pide. Se escriben en un ``.ngiq`` en streaming (datos según se
cierran los segmentos y la tabla al final) y cada pulso lleva sus bloques IQ_BURST_INFO e
IQ_SEGMENT en el NG-PDW.
"""
from __future__ import annotations

import struct
import zlib
from dataclasses import dataclass

import numpy as np

from pulpro.io.gpf import dbm_to_volts
from pulpro.io.ngpdw import NGIQ_HDR, NGIQ_MAGIC, NGIQ_SEG
from pulpro.sim.engine import Block, _slice
from pulpro.sim.intra import IntraCfg, waveform


@dataclass
class SignalCfg:
    activo: bool = False
    fs_mhz: float = 200.0
    rf_mhz: float = 9400.0
    seg_us: float = 50.0
    pre_us: float = 5.0
    ruido_dbm: float = -80.0
    am: bool = False                     # grabar también la envolvente (si no, PULPRO usa |I + jQ|)
    modo: str = "externo"                # "externo" (.ngiq aparte) o "interno" (dentro del NG-PDW)

    def validate(self) -> list[str]:
        e = []
        if self.fs_mhz <= 0:
            e.append("La frecuencia de muestreo debe ser positiva")
        if self.seg_us <= self.pre_us or self.seg_us <= 0:
            e.append("El segmento debe ser más largo que el pretrigger")
        return e

    @property
    def n(self) -> int:
        return int(round(self.seg_us * self.fs_mhz))


class NgiqStream:
    """Fichero .ngiq escrito por segmentos; la tabla y la cabecera definitiva al cerrar."""

    def __init__(self, path: str, cfg: SignalCfg, t0_ns: int, ngpdw_name: str):
        self.path, self.cfg, self.t0, self.name = path, cfg, int(t0_ns), ngpdw_name
        self.fh = open(path, "wb")
        self.fh.write(b"\0" * NGIQ_HDR.size)
        self.pos = NGIQ_HDR.size
        self.table: list[bytes] = []

    def write_segment(self, k: int, t_ns: int, iq: np.ndarray, am: np.ndarray | None):
        """Devuelve (iq_off, iq_len, am_off, am_len, iq_scale, am_scale)."""
        x = np.empty(iq.size * 2)
        x[0::2], x[1::2] = iq.real, iq.imag
        mx = float(np.max(np.abs(x))) or 1.0
        sc = mx / 32767
        bi = np.round(x / sc).astype("<i2").tobytes()
        io = self.pos
        self.fh.write(bi)
        self.pos += len(bi)
        ao = al = 0
        sa = 1.0
        if am is not None:
            ma = float(np.max(am)) or 1.0
            sa = ma / 32767
            ba = np.round(am / sa).astype("<i2").tobytes()
            ao, al = self.pos, len(ba)
            self.fh.write(ba)
            self.pos += al
        self.table.append(NGIQ_SEG.pack(t_ns, io, len(bi), ao, al, sc, sa, k))
        return io, len(bi), ao, al, sc, sa

    def close(self):
        table_off = self.pos
        self.fh.write(b"".join(self.table))
        c = self.cfg
        hdr = NGIQ_HDR.pack(NGIQ_MAGIC, 1, len(self.table), int(round(c.fs_mhz * 1e6)), 3, 1 if c.am else 0,
                            c.rf_mhz, 0.0, self.t0, table_off, NGIQ_HDR.size,
                            self.name.encode("utf-8")[:63].ljust(64, b"\0"), b"\0" * 24, 0)
        hdr = hdr[:-4] + struct.pack("<I", zlib.crc32(hdr[:-4]) & 0xFFFFFFFF)
        self.fh.seek(0)
        self.fh.write(hdr)
        self.fh.close()


SEG_FIELDS = ("io", "il", "ao", "al", "isc", "asc", "seg", "t_ns")


class SignalSynth:
    """Asigna los pulsos a segmentos, sintetiza cada segmento y lo escribe en el .ngiq.

    ``process(block)`` devuelve los pulsos cuyo segmento ya está cerrado (con su información de
    segmento); los del segmento abierto esperan al bloque siguiente. ``flush()`` cierra el último.
    """

    def __init__(self, cfg: SignalCfg, emitters, out: NgiqStream, t0_ns: int, seed: int):
        self.c, self.em, self.out, self.t0 = cfg, emitters, out, int(t0_ns)
        self.rng = np.random.default_rng([seed, 4242])
        self.intra = [IntraCfg(**e.intra) if isinstance(e.intra, dict) else (e.intra or IntraCfg())
                      for e in emitters]
        self.noise_v = float(dbm_to_volts(np.array([cfg.ruido_dbm]))[0])
        self.cache: dict = {}
        self.seg_start = None              # t_start (µs) del segmento abierto
        self.seg_k = 0
        self.pending: Block | None = None  # pulsos del segmento abierto
        self.stats = {"segmentos": 0, "pulsos_fuera_de_banda_senal": 0, "bytes_senal": 0}

    # ------------------------------------------------------------------ síntesis
    def _wave(self, eid: int, pw: float) -> np.ndarray:
        ic = self.intra[eid]
        L = max(1, int(np.ceil(pw * self.c.fs_mhz)))
        if ic.tipo in (4, 6):                                       # Costas y fase aleatoria: por pulso
            return waveform(ic, pw, self.c.fs_mhz, self.rng)
        key = (eid, L)
        w = self.cache.get(key)
        if w is None:
            w = waveform(ic, pw, self.c.fs_mhz, self.rng)
            if len(self.cache) < 4096:
                self.cache[key] = w
        return w

    def _segment(self, t_start: float, b: Block) -> tuple[np.ndarray, np.ndarray | None]:
        c, n = self.c, self.c.n
        sig = (self.noise_v / np.sqrt(2)) * (self.rng.standard_normal(n) + 1j * self.rng.standard_normal(n))
        tt = np.arange(n) / c.fs_mhz
        for i in range(len(b)):
            f = b.pf[i] - c.rf_mhz
            if abs(f) > 0.45 * c.fs_mhz:
                self.stats["pulsos_fuera_de_banda_senal"] += 1
                continue
            p0 = int(round((b.toa[i] - t_start) * c.fs_mhz))
            w = self._wave(int(b.emisor[i]), b.pw[i])
            m = min(w.size, n - p0)
            if m <= 0 or p0 < 0:
                continue
            ph = self.rng.uniform(0, 2 * np.pi)
            sig[p0:p0 + m] += b.pa[i] * w[:m] * np.exp(1j * (2 * np.pi * f * tt[p0:p0 + m] + ph))
        return sig, (np.abs(sig) if c.am else None)

    def _close(self, b: Block) -> dict:
        self.seg_k += 1
        t_ns = self.t0 + int(round(self.seg_start * 1000))
        iq, am = self._segment(self.seg_start, b)
        io, il, ao, al, sc, sa = self.out.write_segment(self.seg_k, t_ns, iq, am)
        self.stats["segmentos"] += 1
        self.stats["bytes_senal"] += il + al
        k = len(b)
        return dict(io=np.full(k, io), il=np.full(k, il), ao=np.full(k, ao), al=np.full(k, al),
                    isc=np.full(k, sc), asc=np.full(k, sa), seg=np.full(k, self.seg_k), t_ns=np.full(k, t_ns))

    # ------------------------------------------------------------------ bloques
    def process(self, b: Block) -> tuple[Block, dict]:
        from pulpro.sim.engine import _concat
        if self.pending is not None and len(self.pending):
            b = _concat([self.pending, b])
        c = self.c
        ready_parts, info_parts = [], []
        i, n = 0, len(b)
        while i < n:
            if self.seg_start is None:
                self.seg_start = b.toa[i] - c.pre_us
            end = self.seg_start + c.seg_us
            # Un pulso entra en el segmento abierto solo si cabe entero (TOA + PW ≤ fin), como exige la
            # especificación de captura; el primero que no cabe cierra el segmento y abre otro con su
            # pretrigger (dos segmentos pueden solaparse en el tiempo). El que abre el segmento siempre entra.
            rt, rw = b.toa[i + 1:], b.pw[i + 1:]
            bad = np.flatnonzero((rt >= end) | (rt + rw > end))
            if bad.size == 0:                                       # aún puede llegar otro pulso: sigue abierto
                break
            j = i + 1 + int(bad[0])
            part = _slice(b, i, j)
            info_parts.append(self._close(part))
            ready_parts.append(part)
            self.seg_start = None
            i = j
        self.pending = _slice(b, i, n)
        if not ready_parts:
            return _slice(b, 0, 0), {k: np.empty(0) for k in SEG_FIELDS}
        from pulpro.sim.engine import _FIELDS
        out = Block(**{f: np.concatenate([getattr(p, f) for p in ready_parts]) for f in _FIELDS})
        info = {k: np.concatenate([d[k] for d in info_parts]) for k in SEG_FIELDS}
        return out, info

    def flush(self) -> tuple[Block, dict]:
        if self.pending is None or not len(self.pending):
            return _slice(self.pending, 0, 0) if self.pending is not None else None, None
        part = self.pending
        info = self._close(part)
        self.pending = None
        return part, info
