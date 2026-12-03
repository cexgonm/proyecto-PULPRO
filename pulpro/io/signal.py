"""Lectura de la señal bruta capturada (carpetas Preprocesado/, Preptek/, Preptek3/, PrepPDA/ y PrepLecroy/).

Una captura segmentada guarda, por cada disparo, un segmento de ``LSeg``
muestras a ``Fm`` MHz y su instante de disparo ``te`` (µs). Cada canal (AM,
FM, I, Q, i16) va en un fichero con la misma raíz y distinta extensión:

=================  ===========================================  ==========
Formato            Extensiones                                  Estado
=================  ===========================================  ==========
TekTronix          .ama/.amb (AM) .fma/.fmb (FM) .i .q          probado con senales_test
PDA (PDA12/500)    .afm (AM+FM) .i .i16                         portado, sin fichero de prueba
LeCroy             .lam .lfm .li .l16                           portado, sin fichero de prueba
TekTronix_PARDO    .tam (AM) .t16 (i16)                         portado, sin fichero de prueba
R&S osciloscopio   .bin (XML) + .Wfm.bin, historial = segmentos  PULPRO, sin fichero real de prueba
Simulador (SII)    .sii (un segmento por pulso, regenerado)     probado con «ficheros sii» (43 ficheros)
NG-PDW             .ngpdw con bloques I/Q y AM, o + .ngiq        PULPRO (señal dentro o en fichero aparte)
=================  ===========================================  ==========

LeCroy está probado con las capturas de ``ejemplos/capturas lecroy`` (Almería 2017).

Osciloscopios Rohde & Schwarz (RTO/RTE/RTP/MXO, ver ``pulpro.io.rohde``): cada adquisición del
historial es un segmento y las entradas se asignan como en LeCroy (``RS_SCOPE_CHANNELS``: CH1 AM,
CH2 FM, CH3 I = FI real, CH4 Q). Los analizadores y generadores R&S (.iq.tar, .iqw, .wv) se
abren como grabación continua.

Normalización igual que SITRADISER: AM en voltios relativos (−1…1), FM en MHz
(``−x·250``) e IQ como ``I − jQ`` (Tektronix) o señal analítica (PDA/LeCroy).

Mejoras de PULPRO:

* Si la captura tiene I y Q pero no AM (p. ej. un NG-PDW grabado sin detector de vídeo),
  la AM se calcula como la envolvente |I + jQ|, para poder preprocesar y medir la forma
  de pulso.
* La FI real (canal i16) se baja a 0 Hz con la FI del fichero (``if_mhz`` de NG-PDW); con
  160 MHz (LeCroy/PDA) se sigue exactamente el procedimiento de SITRADISER.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

import numpy as np
from scipy.signal import hilbert

TEK_EXT = {".ama": "AM", ".amb": "AM", ".fma": "FM", ".fmb": "FM", ".i": "I", ".q": "Q"}
PDA_EXT = {".afm": "AFM", ".i": "I", ".i16": "i16"}
LCRY_EXT = {".lam": "AM", ".lfm": "FM", ".li": "I", ".l16": "i16"}
TEK3_EXT = {".tam": "AM", ".t16": "i16"}
CONT_EXTS = (".wav", ".sigmf-data", ".sigmf-meta", ".cnt", ".wv", ".iq.tar", ".iqw", ".iq", ".bin")
SIGNAL_EXTS = sorted(set(TEK_EXT) | set(PDA_EXT) | set(LCRY_EXT) | set(TEK3_EXT) | {".ngiq", ".sii"}
                     | set(CONT_EXTS))
CONT_SEG = 1 << 16                 # muestras de cada segmento virtual de una grabación continua


class SignalError(IOError):
    pass


@dataclass
class Channel:
    path: str
    fmt: str
    Fm: float                  # MHz (= muestras por µs)
    NSeg: int
    LSeg: int
    header: dict = field(default_factory=dict)


def _find(base: str, ext: str) -> str | None:
    """Busca ``base + ext`` sin distinguir mayúsculas (los ficheros suelen venir en mayúsculas)."""
    folder = os.path.dirname(base) or "."
    stem = os.path.basename(base).lower()
    try:
        for f in os.listdir(folder):
            r, e = os.path.splitext(f)
            if r.lower() == stem and e.lower() == ext:
                return os.path.join(folder, f)
    except OSError:
        return None
    return None


def _text_header(path: str, encoding="latin-1") -> tuple[dict, int]:
    """Cabecera de texto «Clave.:valor» hasta la línea [DATA] (PDA, LeCroy, Tek3)."""
    out, pos = {}, 0
    with open(path, "rb") as fh:
        for raw in fh:
            pos += len(raw)
            line = raw.decode(encoding, "replace").rstrip("\r\n")
            if line.startswith("[DATA]"):
                return out, pos
            if line.startswith("["):
                out["_tipo"] = line
            elif ".:" in line:
                k, v = line.split(".:", 1)
                out[k.strip()] = v.strip()
            if pos > 65536:
                break
    raise SignalError(f"{os.path.basename(path)}: no tiene cabecera [DATA]")


def _num(h: dict, key: str, default=None):
    try:
        return float(h[key].split()[0].replace(",", "."))
    except (KeyError, ValueError, IndexError):
        return default


def _parse_times(blob: bytes) -> np.ndarray:
    """Bloque «1:t1,2:t2,...» de los Tektronix: devuelve los tiempos (s → µs)."""
    txt = blob.decode("latin-1", "replace")
    pairs = re.findall(r"(\d+)\s*:\s*([-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)", txt)
    return np.array([float(v) for _, v in pairs]) * 1e6


class SignalFile:
    """Captura de señal bruta con todos sus canales disponibles."""

    def __init__(self, path: str):
        if not os.path.isfile(path):
            raise SignalError(f"No existe el fichero de señal {path}")
        self.path = os.path.abspath(path)
        self.base, ext = os.path.splitext(self.path)
        ext = ext.lower()
        self.channels: dict[str, Channel] = {}
        self.fmt = ""
        self._te: np.ndarray | None = None
        with open(self.path, "rb") as fh:
            magic = fh.read(4)
        low = self.path.lower()
        from pulpro.io.rohde import is_rs_scope
        if low.endswith(".bin") and is_rs_scope(self.path):
            self._open_rs()
        elif ext == ".sii":
            self._open_sii()
        elif any(low.endswith(e) for e in CONT_EXTS) and magic not in (b"NGFL", b"NGIQ"):
            self._open_continuous()
        elif magic in (b"NGFL", b"NGIQ"):
            self._open_ng(magic)
        elif ext in TEK3_EXT:
            self._open_tek3()
        elif ext in LCRY_EXT:
            self._open_lecroy()
        elif ext in (".afm", ".i16") or (ext == ".i" and self._is_pda(self.path)):
            self._open_pda()
        elif ext in TEK_EXT:
            self._open_tek2()
        else:
            raise SignalError(f"Tipo de fichero de señal no reconocido: {ext}")
        if not self.channels:
            raise SignalError(f"No se ha podido leer ningún canal de {os.path.basename(path)}")
        if "AM" not in self.channels and "I" in self.channels and "Q" in self.channels:
            ci = self.channels["I"]                             # envolvente |I + jQ|
            self.channels["AM"] = Channel(ci.path, "derived", ci.Fm, ci.NSeg, ci.LSeg, dict(ci.header))
        ref = self.channels.get("AM") or next(iter(self.channels.values()))
        self.Fm, self.NSeg, self.LSeg = ref.Fm, ref.NSeg, ref.LSeg
        self.RF = ref.header.get("RF") if self.fmt in ("NG-PDW", "Continua", "SII") else _num(ref.header, "RF")

    # ---------------------------------------------------------------- formatos
    @staticmethod
    def _is_pda(path: str) -> bool:
        try:
            h, _ = _text_header(path)
            return "PDA" in h.get("_tipo", "")
        except (SignalError, OSError):
            return False

    def _open_tek2(self):
        self.fmt = "TekTronix"
        for ext, ch in TEK_EXT.items():
            p = _find(self.base, ext)
            if p is None or ch in self.channels:
                continue
            with open(p, "rb") as fh:
                head = fh.read(27)
            if len(head) < 27:
                continue
            h = np.frombuffer(head[:20], "<i2").astype(float)
            Fm = (32767.0 * h[8] + h[2]) / 1e6
            L = int(2 ** head[20])
            N = int(np.frombuffer(head[21:23], "<i2")[0])
            self.channels[ch] = Channel(p, "tek2", Fm, N, L)

    def _seg_tek2(self, c: Channel, n: int) -> np.ndarray:
        size = os.path.getsize(c.path)
        with open(c.path, "rb") as fh:
            fh.seek(size - ((c.NSeg - n) * c.LSeg + 72))
            return np.frombuffer(fh.read(c.LSeg), np.uint8).astype(float)

    def _te_tek2(self, c: Channel) -> np.ndarray:
        size = os.path.getsize(c.path)
        with open(c.path, "rb") as fh:
            fh.seek(27)
            blob = fh.read(size - c.NSeg * c.LSeg - 72 - 27)
        return _parse_times(blob)[:c.NSeg]

    def _open_pda(self):
        self.fmt = "PDA"
        for ext, ch in PDA_EXT.items():
            p = _find(self.base, ext)
            if p is None:
                continue
            try:
                h, _ = _text_header(p)
            except SignalError:
                continue
            tipo = h.get("_tipo", "")
            if "PDA" not in tipo:
                continue
            m = re.search(r"PDA12\s+(?:sam)?(\d)", tipo)
            ncan = int(m.group(1)) if m else 1
            Fm = _num(h, "Reloj", 0.0)
            L = int(_num(h, "Segmento", 0))
            off = (_num(h, "Offset", 128) - 128) / 128
            N = int((os.path.getsize(p) - 256) // 2 // L) if L else 0
            hdr = dict(h, Ncan=ncan, Offset_n=off, PDA500="500" in tipo)
            if ch == "AFM":
                self.channels["AM"] = Channel(p, "pda", Fm, N, L, hdr)
                if ncan >= 2:
                    self.channels["FM"] = Channel(p, "pda", Fm, N, L, hdr)
            else:
                self.channels[ch] = Channel(p, "pda", Fm, N, L, hdr)

    def _pda_raw(self, c: Channel, n: int):
        h = c.header
        with open(c.path, "rb") as fh:
            if h["PDA500"]:
                fh.seek(256 + (n - 1) * c.LSeg)
                return (np.frombuffer(fh.read(c.LSeg), np.uint8).astype(float) - 128) / 128, None, None
            fh.seek(256 + (n - 1) * c.LSeg * 2)
            ncan, Fm = h["Ncan"], c.Fm
            nw = 6 if ((ncan == 1 and Fm < 100) or (ncan >= 2 and Fm < 50)) else 4
            st = np.frombuffer(fh.read(nw * 2), ">u2").astype(float)
            a = 2 if nw == 6 else 0
            te = (st[a] + st[a + 1] * 2 ** 12 + st[a + 2] * 2 ** 24 + 2 * (n - 1)) / Fm
            if ncan == 1:
                te *= 2
            seg = np.frombuffer(fh.read((c.LSeg - nw) * 2), ">u2").astype(float)
        off = h["Offset_n"]
        if ncan == 1:
            return ((seg - 2048) / 2048 - off) / (1 - off), None, te
        c1 = ((seg[0::2] - 2048) / 2048 - off) / (1 - off)
        c2 = (seg[1::2] - 2048) / 2048
        return c1, c2, te

    def _open_lecroy(self):
        self.fmt = "LeCroy"
        for ext, ch in LCRY_EXT.items():
            p = _find(self.base, ext)
            if p is None:
                continue
            try:
                h, _ = _text_header(p)
            except SignalError:
                continue
            m = re.search(r"LECROY\s+(\d)", h.get("_tipo", ""))
            if not m:
                continue
            N = int(_num(h, "Segmento", 0))
            L = int(_num(h, "Muestras", 0) / N) if N else 0
            self.channels[ch] = Channel(p, "lecroy", _num(h, "Reloj", 0.0), N, L,
                                        dict(h, Ncan=int(m.group(1)), Escala_n=_num(h, "Escala", 1.0),
                                             Offset_n=_num(h, "Offset", 0.0)))

    def _seg_lecroy(self, c: Channel, n: int) -> np.ndarray:
        off = {4: 2, 3: 2, 2: 4, 1: 8}[c.header["Ncan"]]
        with open(c.path, "rb") as fh:
            fh.seek(512 + c.NSeg * 16 + (n - 1) * (c.LSeg + off) + 1)
            seg = np.frombuffer(fh.read(c.LSeg), np.int8).astype(float)
        return seg / 128 * c.header["Escala_n"] / 2 - c.header["Offset_n"]

    def _te_lecroy(self, c: Channel) -> np.ndarray:
        with open(c.path, "rb") as fh:
            fh.seek(512)
            v = np.frombuffer(fh.read(c.NSeg * 16), "<f8")
        return v[0::2] * 1e6

    def _open_tek3(self):
        self.fmt = "TekTronix_PARDO"
        for ext, ch in TEK3_EXT.items():
            p = _find(self.base, ext)
            if p is None:
                continue
            try:
                h, _ = _text_header(p)
            except SignalError:
                continue
            L = int(_num(h, "Segmento", 0))
            N = int(_num(h, "Muestras", 0) / L) if L else 0
            self.channels[ch] = Channel(p, "tek3", _num(h, "Reloj", 0.0), N, L, h)

    def _seg_tek3(self, c: Channel, n: int) -> np.ndarray:
        size = os.path.getsize(c.path)
        with open(c.path, "rb") as fh:
            fh.seek(size - (c.NSeg - (n - 1)) * c.LSeg)
            seg = np.frombuffer(fh.read(c.LSeg), np.uint8).astype(float)
        seg = seg.copy()
        seg[-1] = seg[-2]
        return seg

    def _te_tek3(self, c: Channel) -> np.ndarray:
        size = os.path.getsize(c.path)
        with open(c.path, "rb") as fh:
            fh.seek(256 + 6)
            blob = fh.read(size - 256 - 6 - len(f"CURVE #x{c.NSeg * c.LSeg}") - c.NSeg * c.LSeg - 1)
        return _parse_times(blob)[:c.NSeg]

    def _open_ng(self, magic: bytes):
        """Segmentos I/Q y AM de un NG-PDW (dentro del fichero o en su .ngiq) o de un .ngiq suelto."""
        from pulpro.io.ngpdw import read_ng_segments, read_ngiq
        self.fmt = "NG-PDW"
        if magic == b"NGIQ":
            ih, segs = read_ngiq(self.path)
            idx = os.path.join(os.path.dirname(self.path), ih["ngpdw"]) if ih["ngpdw"] else ""
            if idx and os.path.isfile(idx):                     # misma base de tiempos que los pulsos del índice
                origin = read_ng_segments(idx)[2]
            else:
                origin = ih["t_session_ns"] or (segs[0]["t_ns"] if segs else 0)
        else:
            hdr, segs, origin = read_ng_segments(self.path)
            ext = hdr.get("externo")
            if ext and not os.path.isfile(ext):
                raise SignalError(f"La señal de {os.path.basename(self.path)} está en el fichero aparte "
                                  f"{os.path.basename(ext)}, que no se encuentra junto a él")
        if not segs:
            raise SignalError(f"{os.path.basename(self.path)} no contiene señal I/Q ni AM")
        fm = segs[0]["fs"] / 1e6
        kind = segs[0]["kind"]
        n_iq = segs[0]["iq_len"] // 2 // (2 if kind == 3 else 1)
        n_am = segs[0]["am_len"] // 2
        L = max(n_iq, n_am)
        h = dict(RF=segs[0]["rf"] or None, kind=kind, if_mhz=segs[0]["if_mhz"], segs=segs)
        self._ng_te = np.array([(d["t_ns"] - origin) / 1e3 for d in segs])
        data = segs[0]["data"]
        self.data_path = data
        if n_am:
            self.channels["AM"] = Channel(data, "ng", fm, len(segs), L, h)
        if kind == 3:
            self.channels["I"] = Channel(data, "ng", fm, len(segs), L, h)
            self.channels["Q"] = Channel(data, "ng", fm, len(segs), L, h)
        elif kind == 1:
            self.channels["I"] = Channel(data, "ng", fm, len(segs), L, h)
        elif kind == 4:
            self.channels["i16"] = Channel(data, "ng", fm, len(segs), L, h)

    def _open_rs(self):
        """Osciloscopio Rohde & Schwarz: cada entrada activa es un canal y cada adquisición un segmento."""
        from pulpro.io.rohde import RS_SCOPE_CHANNELS, RsScope
        sc = RsScope(self.path)
        self.rs, self.fmt = sc, "R&S"
        self.path = sc.hdr
        self.base = os.path.splitext(sc.hdr)[0]
        h = sc.header()
        fm = sc.fm_mhz
        for src, _ in sc.sources:
            ch = RS_SCOPE_CHANNELS.get(src)
            if ch and ch not in self.channels:
                self.channels[ch] = Channel(sc.data, "rs", fm, sc.nacq, sc.rl, dict(h, Entrada=f"CH{src}", _src=src))

    def _open_sii(self):
        """Simulador inter/intrapulso: un segmento por pulso, regenerado con genintra (sii_lee.m)."""
        from pulpro.io.sii import SiiError, SiiFile
        try:
            f = SiiFile(self.path)
        except SiiError as e:
            raise SignalError(str(e)) from e
        self.sii, self.fmt = f, "SII"
        L = max(f.seg_len(n) for n in range(1, f.toa.size + 1)) if f.toa.size else 0
        h = {"_tipo": "[SIMULADOR inter/intrapulso]", "RF": f.rf, "Fm (MHz)": f.fm, "BW (MHz)": f.bw,
             "Pulsos": f.toa.size, "Emisores": len(f.bd),
             **{f"Emisor {k + 1}": f.describe_emitter(k) for k in range(len(f.bd))}}
        if f.legacy:
            h["Versión"] = "2004 (numeración de modulaciones sin Costas, corregida)"
        for ch in ("AM", "FM", "I", "Q"):
            self.channels[ch] = Channel(self.path, "sii", f.fm, f.toa.size, L, h)

    def _open_continuous(self):
        """Grabación continua de un receptor (WAV, SigMF, .cnt, R&S .wv, I/Q binario): se ve como
        segmentos consecutivos de CONT_SEG muestras; la AM es la envolvente |I + jQ| (o la de la señal
        analítica si la grabación es real en FI)."""
        from pulpro.io.continuous import ContinuousSignal
        cs = ContinuousSignal(self.path)
        self.cont = cs
        self.fmt = "Continua"
        fm = cs.fs / 1e6
        nseg = max(1, -(-cs.n // CONT_SEG))
        h = dict(RF=(cs.rf - cs.if_) / 1e6 if (cs.rf or cs.if_) else None, if_mhz=0.0)
        self._ng_te = np.arange(nseg) * CONT_SEG / fm
        for ch in ("AM", "I", "Q") if cs.is_complex else ("AM", "I"):
            self.channels[ch] = Channel(self.path, "cont", fm, nseg, CONT_SEG, h)

    def baseband(self, i0: int, i1: int) -> np.ndarray:
        """Muestras complejas en banda base (0 Hz ↔ RF de sintonía) de una grabación continua."""
        cs = self.cont
        x = cs.read(i0, i1)
        if not cs.is_complex:
            x = hilbert(x - x.mean()) if x.size > 1 else x.astype(complex)
            if cs.if_:
                x = x * np.exp(-2j * np.pi * cs.if_ / cs.fs * np.arange(i0, i0 + x.size))
        return x

    def _seg_cont(self, ch: str, n: int) -> np.ndarray:
        z = self.baseband((n - 1) * CONT_SEG, n * CONT_SEG)
        if ch == "AM":
            return np.abs(z)
        return z.imag if ch == "Q" else z.real

    def _seg_ng(self, c: Channel, ch: str, n: int) -> np.ndarray:
        d = c.header["segs"][n - 1]
        with open(c.path, "rb") as fh:
            if ch == "AM":
                fh.seek(d["am_off"])
                return np.frombuffer(fh.read(d["am_len"]), "<i2").astype(float) * d["am_scale"]
            fh.seek(d["iq_off"])
            x = np.frombuffer(fh.read(d["iq_len"]), "<i2").astype(float) * d["iq_scale"]
        if d["kind"] == 3:
            return x[0::2] if ch == "I" else x[1::2]
        return x

    # ----------------------------------------------------------------- lectura
    def has(self, ch: str) -> bool:
        return ch in self.channels

    def te(self) -> np.ndarray:
        """Instante de disparo de cada segmento (µs) — fich_lee_te.m."""
        if self._te is None:
            c = self.channels.get("AM")
            if c is None or c.fmt == "derived":
                c = self.channels.get("I") or next(iter(self.channels.values()))
            if c.fmt in ("ng", "cont"):
                self._te = self._ng_te
            elif c.fmt == "tek2":
                self._te = self._te_tek2(c)
            elif c.fmt == "lecroy":
                self._te = self._te_lecroy(c)
            elif c.fmt == "tek3":
                self._te = self._te_tek3(c)
            elif c.fmt == "rs":
                self._te = self.rs.te_us()
            elif c.fmt == "sii":
                self._te = self.sii.te()
            else:
                self._te = np.array([self._pda_raw(c, n)[2] or 0.0 for n in range(1, c.NSeg + 1)])
        return self._te

    def read(self, ch: str, n: int) -> np.ndarray:
        """Segmento ``n`` (1…NSeg) del canal, normalizado como fich_lee.m."""
        if ch not in self.channels:
            raise SignalError(f"La captura no tiene el canal {ch}")
        c = self.channels[ch]
        if not 1 <= n <= c.NSeg:
            raise SignalError(f"Segmento {n} fuera de rango (1…{c.NSeg})")
        if c.fmt == "derived":
            return np.hypot(self.read("I", n), self.read("Q", n))
        if c.fmt == "cont":
            return self._seg_cont(ch, n)
        if c.fmt == "ng":
            return self._seg_ng(c, ch, n)
        if c.fmt == "tek2":
            seg = (self._seg_tek2(c, n) - 127) / 128
            return -seg * 250 if ch == "FM" else seg
        if c.fmt == "tek3":
            seg = (self._seg_tek3(c, n) - 127) / 128
            if ch == "AM":
                neg = seg[seg < 0]
                if neg.size > 4:
                    seg = (seg + abs(neg.mean())) * 0.5
            return seg
        if c.fmt == "lecroy":
            seg = self._seg_lecroy(c, n)
            return -seg * 250 if ch == "FM" else seg
        if c.fmt == "sii":                                     # fich_lee.m, rama SIMULADOR
            z = self.sii.segment(n)
            if ch == "AM":
                return np.abs(z)
            if ch == "FM":
                from pulpro.analysis.intra import pscfd
                return pscfd(z, 7, 0) * c.Fm
            return z.real if ch == "I" else z.imag
        if c.fmt == "rs":
            seg = self.rs.segment(c.header["_src"], n)
            return -seg * 250 if ch == "FM" else seg
        c1, c2, _ = self._pda_raw(c, n)
        if ch == "FM":
            return -c2 * 250
        return c1

    @property
    def am_derived(self) -> bool:
        """True si la AM no se grabó y se calcula como |I + jQ|."""
        c = self.channels.get("AM")
        return c is not None and c.fmt == "derived"

    def segment_of(self, toa: float) -> int:
        """Último segmento disparado antes del TOA (1…NSeg)."""
        te = self.te()
        k = int(np.searchsorted(te, toa, side="right"))
        return max(1, min(k, te.size))

    def can_iq(self) -> bool:
        return (self.has("I") and (self.has("Q") or self.fmt in ("PDA", "LeCroy", "R&S", "Continua"))) or self.has("i16")

    def iq(self, toa: float, pw: float, pf: float = 0.0, capt_freq: float | None = None,
           nseg: int | None = None) -> tuple[np.ndarray, float, int]:
        """Muestras complejas del pulso (fich_IQ.m). Devuelve (s, Fm, segmento)."""
        if self.fmt == "Continua":                          # directo de la grabación: sin cortes de segmento
            fs = self.Fm
            a = max(0, int(np.ceil(toa * fs)) - 1)             # mismo convenio que fich_IQ.m (base 1)
            return self.baseband(a, a + int(np.floor(pw * fs)) + 1), fs, self.segment_of(toa)
        n = nseg or self.segment_of(toa)
        te = self.te()[n - 1]
        if self.fmt == "SII":                                  # sii_IQ.m
            z = self.sii.segment(n)
            p0 = max(int(np.ceil((toa - te) * self.Fm)), 1)
            p1 = min(int(np.floor(p0 + pw * self.Fm)), z.size)
            return z[p0 - 1:p1] - z.mean(), self.Fm, n
        if self.fmt == "TekTronix" or (self.fmt in ("NG-PDW", "R&S") and self.has("I") and self.has("Q")):
            ci = self.channels["I"]
            p0 = max(1, int(np.ceil((toa - te) * ci.Fm)))
            p1 = min(int(np.floor(p0 + pw * ci.Fm)), ci.LSeg)
            si, sq = self.read("I", n), self.read("Q", n)
            sign = -1j if self.fmt == "TekTronix" else 1j      # NG-PDW y R&S: I + jQ; Tektronix: I − jQ
            return si[p0 - 1:p1] + sign * sq[p0 - 1:p1], ci.Fm, n
        ch = "I" if self.has("I") else "i16"
        c = self.channels[ch]
        p0 = max(int(np.ceil((toa - te) * c.Fm)), 1)
        p1 = min(int(np.floor(p0 + pw * c.Fm)), c.LSeg)
        seg = self.read(ch, n)
        s = hilbert(seg[p0 - 1:p1] - seg.mean())
        if ch == "i16":
            fi = float(c.header.get("if_mhz") or 160.0) if c.fmt == "ng" else 160.0
            if fi == 160.0:                                     # LeCroy/PDA: como fich_IQ.m
                s = s[0::2]
                Fm = c.Fm / 2
                s = np.conj(s * np.exp(-2j * np.pi * 160 * np.arange(1, s.size + 1) / Fm))
                return s, Fm, n
            return s * np.exp(-2j * np.pi * fi * np.arange(1, s.size + 1) / c.Fm), c.Fm, n
        fc = self.RF if self.RF is not None else (capt_freq or 0.0)
        if fc - pf > 0:
            s = np.conj(s)
        return s, c.Fm, n

    def describe(self) -> str:
        chs = ", ".join(f"{k} (|I+jQ|)" if c.fmt == "derived" else
                        f"{k} ({c.header['Entrada']})" if c.fmt == "rs" else
                        f"{k} (regenerado)" if c.fmt == "sii" else f"{k} ({os.path.basename(c.path)})"
                        for k, c in self.channels.items())
        aviso = self.rs.aviso if self.fmt == "R&S" and self.rs.aviso else ""
        return (f"{self.fmt} · {self.NSeg} segmentos de {self.LSeg} muestras a {self.Fm:g} MHz "
                f"({self.LSeg / self.Fm:.2f} µs) · canales: {chs}" + (f" · {aviso}" if aviso else ""))


def signal_for_mcm(pdw) -> str | None:
    """Ruta del fichero de señal asociado a una captura .mcm (info.name o fichero_am)."""
    src = getattr(pdw, "source", "") or ""
    if pdw.info.get("senal") and os.path.isfile(src):       # NG-PDW con la señal en el propio fichero
        return src
    fs_ = pdw.info.get("fichero_senal")                    # grabación continua preprocesada
    if isinstance(fs_, str) and fs_:
        for cand in (fs_, os.path.join(os.path.dirname(src), os.path.basename(fs_))):
            if os.path.isfile(cand):
                return cand
    folder = os.path.dirname(src)
    names = [pdw.info.get("name"), pdw.info.get("fichero_am")]
    for nm in names:
        if not nm or not isinstance(nm, str):
            continue
        nm = nm.replace("\\", "/").split("/")[-1]
        for cand in (os.path.join(folder, nm), nm):
            stem, ext = os.path.splitext(cand)
            hit = _find(stem, ext.lower())
            if hit:
                return hit
    if src:
        stem = os.path.splitext(src)[0]
        for ext in (".ama", ".amb", ".afm", ".lam", ".tam"):
            hit = _find(stem, ext)
            if hit:
                return hit
    return None
