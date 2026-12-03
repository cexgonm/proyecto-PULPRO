"""Ficheros NG-PDW (formato de la «Guía para el Programador: Formatos NG-PDW / NG-CDW», doc. 13).

Estructura del fichero (apartado 3)::

    NG_File_Header (182 B, magic 'NGFL')
    [índice opcional] [bloque I/Q] [bloque AM]
    Bloque de mensajes: secuencia de mensajes de streaming
        cabecera común (32 B, magic 0x4E47 'NG') + payload TLV
        TLV 0x0101 PDW_CORE (36 B) · 0x0102 PDW_EXTENDED (16 B) · 0x0103 PDW_PRI_PATTERN (10 B) …

La guía tiene incoherencias; este módulo las resuelve así (ver docs/FORMATO_NGPDW.md):

* Cabecera de mensaje: los campos suman 30 bytes, pero la tabla y el texto dicen
  32. Se escriben 32 (2 bytes de relleno a cero al final). Al leer se aceptan
  las dos variantes.
* CRC32 (zlib) de todo el mensaje con el campo crc32 a cero, como en el
  ejemplo en Python. Al leer se aceptan también otras dos interpretaciones y
  se informa de los mensajes con CRC incorrecto.
* PDW_CORE sigue la struct de C (``<QIfffffHBB``); el ejemplo en Python cambia
  el orden de pw y pa.
* ``toa_ns`` es absoluto (UTC). ``t0_utc_ns`` de la cabecera es el TOA del
  primer pulso del mensaje.
* Todo en little-endian, como los ejemplos.
* ``ipm_type`` (revisión 3, ``file_version`` = 3): código TMT intrapulso NyP de 1 byte
  (``pulpro.core.tmt``). En los ficheros con ``file_version`` = 1 (revisiones 1 y 2) era el
  código MOP de SITRADISER (0 ESP, 1 CW, 2 FASE, 3 FREC; 255 = desconocido); el lector los
  distingue por la versión.
* TLV 0x0106 PDW_PRI_FIRSTLOOK (revisión 3, ``<fBB``, 6 B): PRI rápido por pulso calculado en la
  FPGA (µs), confianza (0–100 %) y estado (bit 0 LOCKED, bit 1 sospecha de jitter, bit 2 sospecha
  de entrelazado, bit 3 PRI deducida de un DTOA múltiplo). No vinculante: PDW_PRI_PATTERN sigue
  siendo el patrón clasificado.

Señal I/Q y AM (apartado 3.3), para trabajar como el .mcm + .lam/.lfm/.li/.l16 antiguos:
una grabación segmentada cuyo índice es el propio fichero de pulsos. Dos modalidades:

* **interna**: los segmentos van en los bloques I/Q y AM del propio NG-PDW (apartado 3.3);
  un solo fichero, para extractos que se comparten;
* **externa**: los segmentos van en un fichero aparte ``<raíz>.ngiq`` y el NG-PDW los
  señala; para grabaciones completas (el digitalizador y el ESM escriben cada uno el suyo y
  los PDW se pueden mover sin los gigas de señal). En la cabecera del NG-PDW ``iq_flag`` y
  ``am_env_flag`` quedan a 0 (no hay señal local) y ``reserved`` empieza por
  ``PULPRO-IQ-EXT`` seguido de iq_flag, am_flag y el nombre del .ngiq. Los offsets de
  IQ_BURST_INFO e IQ_SEGMENT apuntan dentro del .ngiq.

Fichero .ngiq (definido por PULPRO; la guía no lo especifica), little-endian::

    cabecera 144 B: 'NGIQ' · versión · nº segmentos · fs_hz · tipo (1 I, 3 I+Q, 4 FI)
                    · hay AM · RF MHz · FI MHz · inicio de sesión ns · offset tabla
                    · offset datos · nombre del NG-PDW (64 B) · reservado · CRC32
    tabla: por segmento (44 B) instante de disparo ns · offset y bytes I/Q · offset y
           bytes AM · escala I/Q · escala AM · nº de segmento original
    datos: bloque I/Q y bloque AM en int16

El .ngiq se puede abrir solo (como un .lam): lleva su tabla de segmentos.

* Se guardan solo los segmentos que contienen los pulsos grabados, en ``int16``
  little-endian (formato 0x03): bloque I/Q (``iq_flag`` 1 = I, 3 = I+Q
  entrelazadas; la muestra compleja es I + jQ, frecuencia positiva por encima de la RF
  de sintonía; desde Tektronix, que usa I − jQ, se guarda −Q) y bloque AM
  (``am_env_flag`` = 1, opcional: sin AM y con I+Q, PULPRO usa |I + jQ|). ``fs_hz`` = muestreo.
* Cada pulso lleva su IQ_BURST_INFO (0x0301) con el offset y la longitud de su
  segmento en el fichero. **Cambio respecto a la guía:** ``center_freq_hz`` pasa de
  ``uint32`` (máx. 4,29 GHz, insuficiente por encima de la banda S) a ``uint64``, así que
  el bloque es ``<IQBBQI`` (26 B). El lector acepta también el de 22 B de la guía
  (``<IIBBQI``), que distingue por la longitud del TLV.
* Extensión PULPRO 0x0F01 IQ_SEGMENT (``<QffffQIIB``, 41 B), tras el
  IQ_BURST_INFO: instante de disparo del segmento (ns, misma base que toa_ns),
  escala de las muestras I/Q y AM (valor = int16 × escala), FI de las muestras
  (MHz; 160 en la FI de 160 MHz de LeCroy/PDA, 0 en banda base), RF de sintonía
  (MHz), offset y longitud del segmento AM, nº de segmento original y tipo de
  muestras (1 I, 2 Q, 3 I+Q, 4 FI real). La guía permite bloques TLV nuevos: un
  lector que no la conozca la salta.
"""
from __future__ import annotations

import datetime as dt
import os
import struct
import time
import zlib

import numpy as np

from pulpro.core.pdw import PDWSet
from pulpro.io.gpf import dbm_to_volts, volts_to_dbm

NG_EXTS = (".ngpdw", ".ngf", ".ng")
FILE_MAGIC = b"NGFL"
MSG_MAGIC = 0x4E47
FILE_HDR = struct.Struct("<4sIQQ32sddfIBBQQQQ64sI")          # 182 bytes
MSG_HDR = struct.Struct("<HBBBBIIQII")                         # 30 bytes de campos
MSG_HDR_LEN = 32
TLV = struct.Struct("<HH")
PDW_CORE = struct.Struct("<QIfffffHBB")                        # 36 bytes
PDW_EXT = struct.Struct("<fBBBBQ")                             # 16 bytes
PDW_PRI = struct.Struct("<ffBB")                               # 10 bytes
PDW_FL = struct.Struct("<fBB")                                 # 6 bytes (rev. 3: PRI first-look)
IQ_BURST = struct.Struct("<IQBBQI")                            # 26 bytes (center_freq_hz u64, PULPRO)
IQ_BURST_V1 = struct.Struct("<IIBBQI")                         # 22 bytes (guía: center_freq_hz u32)
IQ_SEG = struct.Struct("<QffffQIIB")                           # 41 bytes (extensión PULPRO)
T_CORE, T_EXT, T_PRI, T_FL, T_CTRL_PROFILE = 0x0101, 0x0102, 0x0103, 0x0106, 0x0401
FILE_VERSION = 3                    # revisión 3: ipm_type = TMT NyP; 1 = revisiones 1 y 2 (ipm_type = MOP)
FL_LOCKED, FL_JITTER, FL_INTERLEAVED, FL_SUBHARMONIC = 1, 2, 4, 8
T_IQ_BURST, T_IQ_SEG = 0x0301, 0x0F01
IQ_KINDS = {1: "I", 2: "Q", 3: "I+Q", 4: "FI real"}
NGIQ_MAGIC = b"NGIQ"
NGIQ_EXT = ".ngiq"
NGIQ_HDR = struct.Struct("<4sIIIBBxxffqQQ64s24sI")             # 144 bytes
NGIQ_SEG = struct.Struct("<qQIQIffI")                          # 44 bytes
EXT_MARK = b"PULPRO-IQ-EXT\0"                                   # 14 bytes en NG_File_Header.reserved
MSG_PDW, MSG_CONTROL = 0x01, 0x04
PROFILES = {"A": 1, "B": 2, "C": 3}


class NGPDWError(ValueError):
    pass


def _crc(msg: bytearray) -> int:
    m = bytearray(msg)
    m[26:30] = b"\0\0\0\0"
    return zlib.crc32(bytes(m)) & 0xFFFFFFFF


# ====================================================================== ESCRITURA
def session_start_ns(info: dict) -> int:
    """Inicio de sesión: t0 del propio fichero (GPF, NG-PDW); si no, Fecha/Hora del .mcm; si no, 0 (desconocido)."""
    t0 = int(info.get("t0_utc_ns") or 0)
    if t0:
        return t0
    def txt(v, default=""):                                   # en .mcm los campos vacíos son arrays vacíos
        if v is None or (isinstance(v, np.ndarray) and v.size == 0):
            return default
        return str(v.item() if isinstance(v, np.ndarray) and v.size == 1 else v).strip() or default

    f, h = txt(info.get("Fecha")), txt(info.get("Hora"), "00:00:00")
    for fmt in ("%d/%m/%Y %H:%M:%S", "%d-%m-%Y %H:%M:%S", "%Y-%m-%d %H:%M:%S"):
        try:
            d = dt.datetime.strptime(f"{f} {h}", fmt).replace(tzinfo=dt.timezone.utc)
            return int(d.timestamp()) * 1_000_000_000
        except ValueError:
            continue
    return 0
def write_ngpdw(path: str, pdw: PDWSet, idx: np.ndarray | None = None, profile: str = "B",
                sensor_id: int = 1, esm_id: str | None = None, per_frame: int = 256,
                pri: dict | None = None, signal=None, signal_mode: str = "interno") -> int:
    """Graba un fichero NG-PDW con todos los pulsos o con un subconjunto. Devuelve el nº de pulsos.

    pri: arrays de la captura completa (pri_min, pri_max, pri_tipo, pri_n) con el patrón PRI
    precalculado; los pulsos con pri_tipo >= 0 llevan además un bloque PDW_PRI_PATTERN (0x0103).
    Si no se da, se usa el que traiga la propia captura.

    signal: captura de señal segmentada (``pulpro.io.signal.SignalFile``) cuyo índice son estos
    pulsos; se guardan los segmentos que contienen los pulsos grabados (perfil B o C).
    signal_mode: "interno" (en el propio NG-PDW) o "externo" (fichero ``<raíz>.ngiq``).
    """
    idx = np.arange(len(pdw)) if idx is None else np.asarray(idx, dtype=int)
    n = idx.size
    if n == 0:
        raise NGPDWError("No hay pulsos que grabar")
    if not os.path.splitext(path)[1]:
        path += NG_EXTS[0]
    t0 = session_start_ns(pdw.info)
    g = lambda k, d=np.nan: (np.asarray(pdw.get(k), float)[idx] if pdw.has(k) else np.full(n, d))
    toa_ns = t0 + np.round(g("toa") * 1000).astype(np.int64)
    pw_ns = np.clip(np.round(np.nan_to_num(g("pw"), nan=0) * 1000), 0, 2 ** 32 - 1).astype(np.uint32)
    pf, bw = g("pf"), g("pbw", 0.0)
    pa_dbm = volts_to_dbm(g("pa")) if pdw.has("pa") else np.full(n, np.nan)
    snr, aoa = g("snr"), g("aoa")
    chan = np.nan_to_num(g("chan", 0), nan=0).astype(int)
    from pulpro.core import tmt
    ipm = tmt.from_pulpro(g("ttc") if pdw.has("ttc") else None, g("mop") if pdw.has("mop") else None, n)
    fmop = np.isin(ipm, list(tmt.FMOP))
    with np.errstate(divide="ignore", invalid="ignore"):
        slope = np.where(fmop & (pw_ns > 0), np.nan_to_num(bw) / (pw_ns / 1000.0), 0.0)
    fl = g("pri_fl") if pdw.has("pri_fl") else np.full(n, np.nan)
    fl_conf = np.clip(np.nan_to_num(g("pri_fl_conf", 0.0)) * 100, 0, 100).round().astype(int)
    fl_flags = np.nan_to_num(g("pri_fl_flags", 0.0)).astype(int) & 0xFF
    prof = PROFILES.get(profile.upper(), 2)
    if pri is None and pdw.has("pri_tipo"):
        pri = {k: pdw.get(k) for k in ("pri_min", "pri_max", "pri_tipo", "pri_n") if pdw.has(k)}
    if pri:
        p_code = np.nan_to_num(np.asarray(pri["pri_tipo"], float)[idx], nan=-1).astype(int)
        p_min = np.asarray(pri.get("pri_min", np.full(len(pdw), np.nan)), float)[idx]
        p_max = np.asarray(pri.get("pri_max", np.full(len(pdw), np.nan)), float)[idx]
        p_n = np.nan_to_num(np.asarray(pri.get("pri_n", np.ones(len(pdw))), float)[idx]).astype(int)
    else:
        p_code = np.full(n, -1)
    esm_id = esm_id or str(pdw.info.get("esm_id") or pdw.info.get("serie") or "PULPRO")
    out = bytearray(FILE_HDR.size)
    seq = 0
    sig_hdr = (0, 0, 0, 0, 0, 0, 0)
    reserved = b"\0" * 64
    seg_tlv: dict[int, bytes] = {}
    pulse_seg = np.full(n, -1)
    if signal is not None:
        if prof < 2:
            raise NGPDWError("La señal I/Q solo se graba en los perfiles B y C (el A es solo PDW_CORE)")
        pk = _pack_signal(signal, g("toa"), t0, g("pw", 0.0))
        pulse_seg = pk["pulse_seg"]
        if signal_mode == "externo":
            iq_path = os.path.splitext(path)[0] + NGIQ_EXT
            offs = _write_ngiq(iq_path, pk, t0, os.path.basename(path))
            seg_tlv = _seg_tlvs(pk, offs)
            sig_hdr = (pk["fs"], 0, 0, 0, 0, 0, 0)
            name = os.path.basename(iq_path).encode("utf-8")[:48]
            reserved = (EXT_MARK + bytes([pk["iq_flag"], pk["am_flag"]]) + name).ljust(64, b"\0")
        elif signal_mode == "interno":
            offs = _layout(pk, FILE_HDR.size)
            seg_tlv = _seg_tlvs(pk, offs)
            iq_len, am_len = offs["iq_len"], offs["am_len"]
            sig_hdr = (pk["fs"], pk["iq_flag"], pk["am_flag"], FILE_HDR.size if iq_len else 0, iq_len,
                       FILE_HDR.size + iq_len if am_len else 0, am_len)
            out += b"".join(p[2] for p in pk["parts"]) + b"".join(p[3] for p in pk["parts"])
        else:
            raise NGPDWError(f"Modalidad de señal desconocida: {signal_mode}")

    def message(msg_type: int, t0_ns: int, payload: bytes) -> bytes:
        nonlocal seq
        hdr = bytearray(MSG_HDR.pack(MSG_MAGIC, 1, msg_type, prof, 0, sensor_id, seq, t0_ns,
                                     MSG_HDR_LEN + len(payload), 0)) + b"\0\0"
        msg = hdr + payload
        msg[26:30] = struct.pack("<I", _crc(msg))
        seq += 1
        return bytes(msg)

    ctrl = bytes([prof])
    out += message(MSG_CONTROL, int(toa_ns[0]), TLV.pack(T_CTRL_PROFILE, 1) + ctrl)
    for a in range(0, n, per_frame):
        parts = []
        for i in range(a, min(n, a + per_frame)):
            core = PDW_CORE.pack(int(toa_ns[i]), int(pw_ns[i]), float(pf[i]), float(bw[i]), float(pa_dbm[i]),
                                 float(snr[i]), float(aoa[i]), int(chan[i]) & 0xFFFF, 1, 0)
            parts.append(TLV.pack(T_CORE, len(core)) + core)
            if prof >= 2:
                ext = PDW_EXT.pack(float(slope[i]), int(ipm[i]) & 0xFF, 0, 0, 0, 0)
                parts.append(TLV.pack(T_EXT, len(ext)) + ext)
            if p_code[i] >= 0:
                pp = PDW_PRI.pack(float(p_min[i]), float(p_max[i]), int(p_code[i]) & 0xFF, int(p_n[i]) & 0xFF)
                parts.append(TLV.pack(T_PRI, len(pp)) + pp)
            if np.isfinite(fl[i]):
                pf_ = PDW_FL.pack(float(fl[i]), int(fl_conf[i]), int(fl_flags[i]))
                parts.append(TLV.pack(T_FL, len(pf_)) + pf_)
            if pulse_seg[i] >= 0:
                parts.append(seg_tlv[int(pulse_seg[i])])
        out += message(MSG_PDW, int(toa_ns[a]), b"".join(parts))
    esm = esm_id.encode("utf-8")[:31].ljust(32, b"\0")
    end_ns = int(toa_ns[-1] + pw_ns[-1])
    hdr = FILE_HDR.pack(FILE_MAGIC, FILE_VERSION, t0, end_ns, esm, float(pdw.info.get("esm_lat", 0.0) or 0.0),
                        float(pdw.info.get("esm_lon", 0.0) or 0.0), float(pdw.info.get("esm_alt_m", 0.0) or 0.0),
                        *sig_hdr, reserved, 0)
    crc = zlib.crc32(hdr[:-4]) & 0xFFFFFFFF
    out[:FILE_HDR.size] = hdr[:-4] + struct.pack("<I", crc)
    with open(path, "wb") as fh:
        fh.write(out)
    return n


def _pack_continuous(sig, toa_us: np.ndarray, pw_us: np.ndarray, t0_ns: int, pre_us: float = 2.0) -> dict:
    """Grabación continua: un segmento alrededor de cada pulso (o grupo de pulsos que caben enteros),
    como los dispara la FPGA, con la I/Q en banda base (tipo 3). La AM no se guarda: es |I + jQ|."""
    fs = sig.Fm
    pw_us = np.nan_to_num(np.asarray(pw_us, float), nan=0.0)
    L = int(np.ceil((pre_us * 2 + float(np.max(pw_us)) if pw_us.size else 10.0) * fs))
    L = min(max(L, 64), 1 << 20)
    seg = np.full(toa_us.size, -1)
    parts, k, i = [], 0, 0
    order = np.argsort(toa_us, kind="stable")
    while i < order.size:
        s0 = max(0, int(np.floor((toa_us[order[i]] - pre_us) * fs)))
        end = (s0 + L) / fs
        j = i + 1
        while j < order.size and toa_us[order[j]] + pw_us[order[j]] <= end:
            j += 1
        k += 1
        seg[order[i:j]] = k
        z = sig.baseband(s0, s0 + L)
        if z.size < L:
            z = np.concatenate([z, np.zeros(L - z.size, complex)])
        x = np.empty(2 * L)
        x[0::2], x[1::2] = z.real, z.imag
        mx = float(np.max(np.abs(x))) or 1.0
        parts.append((k, t0_ns + int(round(s0 / fs * 1000)), np.round(x / (mx / 32767)).astype("<i2").tobytes(), b"",
                      mx / 32767, 1.0))
        i = j
    return dict(pulse_seg=seg, parts=parts, kind=3, if_mhz=0.0, rf=float(sig.RF or 0.0),
                fs=int(round(fs * 1e6)), iq_flag=3, am_flag=0)


def _pack_signal(sig, toa_us: np.ndarray, t0_ns: int, pw_us: np.ndarray | None = None) -> dict:
    """Segmentos de señal que contienen los pulsos, ya convertidos a int16."""
    if getattr(sig, "fmt", "") == "Continua":
        return _pack_continuous(sig, toa_us, pw_us if pw_us is not None else np.zeros(toa_us.size), t0_ns)
    te = sig.te()
    seg = np.array([sig.segment_of(t) for t in toa_us])
    dur = sig.LSeg / sig.Fm
    inside = (toa_us >= te[seg - 1]) & (toa_us - te[seg - 1] < dur)
    seg = np.where(inside, seg, -1)
    used = sorted(set(int(k) for k in seg if k > 0))
    if sig.has("I") and sig.has("Q"):
        kind, chans, if_mhz = 3, ("I", "Q"), 0.0
    elif sig.has("I"):
        kind, chans, if_mhz = 1, ("I",), 0.0
    elif sig.has("i16"):
        c16 = sig.channels["i16"]
        kind, chans, if_mhz = 4, ("i16",), float(c16.header.get("if_mhz") or 160.0) if c16.fmt == "ng" else 160.0
    else:
        kind, chans, if_mhz = 0, (), 0.0
    from pulpro.analysis.preproc import _am_scale
    am_k = _am_scale(sig) if sig.has("AM") and not getattr(sig, "am_derived", False) else 0.0
    parts = []                                              # la AM calculada |I+jQ| no se graba
    for k in used:
        ch = [sig.read(c, k) for c in chans]
        if kind == 3 and sig.fmt != "NG-PDW":
            ch[1] = -ch[1]                                  # NG-PDW guarda I + jQ; Tektronix usa I − jQ
        x = np.stack(ch, axis=1).ravel() if chans else np.empty(0)
        mx = float(np.max(np.abs(x))) if x.size else 0.0
        sc = mx / 32767 if mx > 0 else 1.0
        a = sig.read("AM", k) * am_k if am_k else np.empty(0)
        ma = float(np.max(np.abs(a))) if a.size else 0.0
        sa = ma / 32767 if ma > 0 else 1.0
        parts.append((k, t0_ns + int(round(te[k - 1] * 1000)), np.round(x / sc).astype("<i2").tobytes(),
                      np.round(a / sa).astype("<i2").tobytes(), sc, sa))
    return dict(pulse_seg=seg, parts=parts, kind=kind, if_mhz=if_mhz, rf=float(sig.RF or 0.0),
                fs=int(round(sig.Fm * 1e6)), iq_flag={3: 3, 1: 1, 4: 1}.get(kind, 0),
                am_flag=1 if am_k else 0)


def _layout(pk: dict, start: int) -> dict:
    """Offsets de cada segmento: bloque I/Q seguido del bloque AM a partir de ``start``."""
    iq_len = sum(len(p[2]) for p in pk["parts"])
    am_len = sum(len(p[3]) for p in pk["parts"])
    o_iq, o_am, offs = start, start + iq_len, {}
    for p in pk["parts"]:
        offs[p[0]] = (o_iq, o_am if p[3] else 0)
        o_iq += len(p[2])
        o_am += len(p[3])
    return dict(seg=offs, iq_len=iq_len, am_len=am_len)


def _seg_tlvs(pk: dict, offs: dict) -> dict[int, bytes]:
    tlv = {}
    rf = pk["rf"]
    for k, t_ns, bi, ba, sc, sa in pk["parts"]:
        o_iq, o_am = offs["seg"][k]
        burst = IQ_BURST.pack(pk["fs"], int(round(rf * 1e6)), 0x03, 0x00, o_iq, len(bi))
        ext = IQ_SEG.pack(max(t_ns, 0), sc, sa, pk["if_mhz"], rf, o_am, len(ba), k, pk["kind"])
        tlv[k] = TLV.pack(T_IQ_BURST, len(burst)) + burst + TLV.pack(T_IQ_SEG, len(ext)) + ext
    return tlv


def _write_ngiq(path: str, pk: dict, t0_ns: int, ngpdw_name: str) -> dict:
    nseg = len(pk["parts"])
    table_off = NGIQ_HDR.size
    data_off = table_off + nseg * NGIQ_SEG.size
    offs = _layout(pk, data_off)
    table = b"".join(NGIQ_SEG.pack(t_ns, offs["seg"][k][0], len(bi), offs["seg"][k][1], len(ba), sc, sa, k)
                     for k, t_ns, bi, ba, sc, sa in pk["parts"])
    hdr = NGIQ_HDR.pack(NGIQ_MAGIC, 1, nseg, pk["fs"], pk["kind"], pk["am_flag"], pk["rf"], pk["if_mhz"],
                        int(t0_ns), table_off, data_off, ngpdw_name.encode("utf-8")[:63].ljust(64, b"\0"),
                        b"\0" * 24, 0)
    hdr = hdr[:-4] + struct.pack("<I", zlib.crc32(hdr[:-4]) & 0xFFFFFFFF)
    with open(path, "wb") as fh:
        fh.write(hdr)
        fh.write(table)
        for p in pk["parts"]:
            fh.write(p[2])
        for p in pk["parts"]:
            fh.write(p[3])
    return offs


def read_ngiq(path: str) -> tuple[dict, list[dict]]:
    """Cabecera y segmentos de un fichero .ngiq (señal aparte de un NG-PDW)."""
    with open(path, "rb") as fh:
        head = fh.read(NGIQ_HDR.size)
        if len(head) < NGIQ_HDR.size or head[:4] != NGIQ_MAGIC:
            raise NGPDWError(f"{os.path.basename(path)} no es un fichero de señal .ngiq")
        (_m, ver, nseg, fs, kind, am_flag, rf, if_mhz, t0, table_off, data_off, name, _r,
         crc) = NGIQ_HDR.unpack(head)
        fh.seek(table_off)
        table = fh.read(nseg * NGIQ_SEG.size)
    hdr = dict(version=ver, fs_hz=fs, kind=kind, am_flag=am_flag, rf=rf, if_mhz=if_mhz, t_session_ns=t0,
               ngpdw=name.split(b"\0", 1)[0].decode("utf-8", "replace"),
               crc_ok=zlib.crc32(head[:-4]) & 0xFFFFFFFF == crc)
    segs = []
    for i in range(nseg):
        ts, io, il, ao, al, sc, sa, k = NGIQ_SEG.unpack_from(table, i * NGIQ_SEG.size)
        segs.append(dict(t_ns=ts, iq_scale=sc, am_scale=sa, if_mhz=if_mhz, rf=rf, am_off=ao, am_len=al, seg=k,
                         kind=kind, fs=fs, iq_off=io, iq_len=il, fmt=0x03, data=os.path.abspath(path)))
    return hdr, sorted(segs, key=lambda d: d["t_ns"])


def external_signal(path: str, reserved: bytes) -> tuple[str, int, int] | None:
    """(ruta del .ngiq, iq_flag, am_flag) si el NG-PDW tiene la señal en un fichero aparte."""
    if not reserved.startswith(EXT_MARK):
        return None
    iq_flag, am_flag = reserved[len(EXT_MARK)], reserved[len(EXT_MARK) + 1]
    name = reserved[len(EXT_MARK) + 2:].split(b"\0", 1)[0].decode("utf-8", "replace")
    folder = os.path.dirname(os.path.abspath(path))
    cand = [os.path.join(folder, name)] if name else []
    cand.append(os.path.splitext(os.path.abspath(path))[0] + NGIQ_EXT)
    hit = next((c for c in cand if os.path.isfile(c)), cand[0])
    return hit, iq_flag, am_flag


def read_ng_segments(path: str) -> tuple[dict, list[dict], int]:
    """Segmentos de señal de un NG-PDW: (cabecera, segmentos ordenados por instante, origen ns de los TOA)."""
    buf = open(path, "rb").read()
    h = FILE_HDR.unpack_from(buf, 0)
    hdr = dict(fs_hz=h[8], iq_flag=h[9], am_flag=h[10], iq_off=h[11], iq_len=h[12], am_off=h[13], am_len=h[14],
               s_start=h[2])
    ext = external_signal(path, h[15])
    data = ext[0] if ext else os.path.abspath(path)
    if ext:
        hdr["externo"] = ext[0]
    segs: dict[int, dict] = {}
    pos = max(FILE_HDR.size, hdr["iq_off"] + hdr["iq_len"], hdr["am_off"] + hdr["am_len"])
    first_toa = None
    L = len(buf)
    while pos + 30 <= L:
        if int.from_bytes(buf[pos:pos + 2], "little") != MSG_MAGIC:
            nxt = buf.find(b"GN", pos + 1)
            if nxt < 0:
                break
            pos = nxt
            continue
        flen = MSG_HDR.unpack_from(buf, pos)[8]
        if flen < 30 or pos + flen > L:
            pos += 2
            continue
        p, end = pos + _payload_start(buf, pos, flen), pos + flen
        burst = None
        while p + 4 <= end:
            t, ln = TLV.unpack_from(buf, p)
            v = p + 4
            if v + ln > end:
                break
            if t == T_CORE:
                toa = PDW_CORE.unpack_from(buf, v)[0]
                first_toa = toa if first_toa is None else min(first_toa, toa)
            elif t == T_IQ_BURST and ln >= IQ_BURST_V1.size:
                burst = (IQ_BURST if ln >= IQ_BURST.size else IQ_BURST_V1).unpack_from(buf, v)
            elif t == T_IQ_SEG and ln >= IQ_SEG.size and burst is not None:
                ts, sc, sa, if_mhz, rf, ao, al, k, kind = IQ_SEG.unpack_from(buf, v)
                fs, cf, fmt, _cmp, io, il = burst
                segs.setdefault((io, ao), dict(t_ns=ts, iq_scale=sc, am_scale=sa, if_mhz=if_mhz, rf=rf, am_off=ao,
                                               am_len=al, seg=k, kind=kind, fs=fs, iq_off=io, iq_len=il, fmt=fmt,
                                               data=data, center_freq_hz=cf))
                burst = None
            p = v + ln
        pos = end
    s0 = int(hdr["s_start"])
    origin = s0 if first_toa is not None and 0 < s0 <= first_toa else (first_toa or 0)
    return hdr, sorted(segs.values(), key=lambda d: d["t_ns"]), origin


# ======================================================================= LECTURA
def is_ngpdw(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(4) == FILE_MAGIC


def _payload_start(buf: bytes, pos: int, frame_len: int) -> int:
    """32 bytes según la tabla; 30 si el emisor siguió literalmente el ejemplo en Python."""
    for hl in (MSG_HDR_LEN, 30):
        if pos + hl + 4 <= pos + frame_len:
            t, ln = TLV.unpack_from(buf, pos + hl)
            if (t >> 8) in (1, 2, 3, 4) and pos + hl + 4 + ln <= pos + frame_len:
                return hl
    return MSG_HDR_LEN


def _tlv_layout(buf, p: int, end: int):
    """Disposición de los bloques TLV del primer pulso de un mensaje: [(tipo, longitud)] y tamaño."""
    if p + 4 > end:
        return None, 0
    t, ln = TLV.unpack_from(buf, p)
    if t != T_CORE or ln < PDW_CORE.size:
        return None, 0
    sig, q = [], p
    while q + 4 <= end:
        t, ln = TLV.unpack_from(buf, q)
        if (t == T_CORE and sig) or q + 4 + ln > end:
            break
        sig.append((t, ln))
        q += 4 + ln
    return tuple(sig), q - p


_FIELDS = {T_CORE: [("toa", "<u8"), ("pw", "<u4"), ("f", "<f4"), ("bw", "<f4"), ("pa", "<f4"), ("snr", "<f4"),
                    ("aoa", "<f4"), ("ch", "<u2"), ("valid", "u1"), ("flags", "u1")],
           T_EXT: [("slope", "<f4"), ("ipm", "u1"), ("coh", "u1"), ("clip", "u1"), ("drop", "u1"), ("gps", "<u8")],
           T_PRI: [("pmin", "<f4"), ("pmax", "<f4"), ("pcode", "u1"), ("pn", "u1")],
           T_FL: [("fl", "<f4"), ("flc", "u1"), ("flf", "u1")]}
_SIZES = {T_CORE: PDW_CORE.size, T_EXT: PDW_EXT.size, T_PRI: PDW_PRI.size, T_FL: PDW_FL.size}


def _layout_dtype(sig) -> np.dtype:
    fields, seen = [], set()
    for i, (t, ln) in enumerate(sig):
        fields += [(f"_t{i}", "<u2"), (f"_l{i}", "<u2")]
        known = _FIELDS.get(t) if ln == _SIZES.get(t) and t not in seen else None
        if known:
            fields += known
            seen.add(t)
        else:
            fields.append((f"_v{i}", f"V{ln}"))
    return np.dtype(fields)


_COLS = ("toa_ns", "pw_ns", "pf", "bw", "pa", "snr", "aoa", "chan", "valid", "ipm", "pmin", "pmax", "pcode", "pn",
         "fl", "flc", "flf")


def _slow_message(buf, p: int, end: int, t0: int, cols: dict) -> None:
    """Mensaje con pulsos de disposición variable: bloque a bloque (lectura general)."""
    last_core = False
    while p + 4 <= end:
        t, ln = TLV.unpack_from(buf, p)
        v = p + 4
        if v + ln > end:
            break
        if t == T_CORE and ln >= PDW_CORE.size:
            toa, pwn, f, bwv, pa, snr, aoa, ch, valid, _fl = PDW_CORE.unpack_from(buf, v)
            if toa < t0 // 2 and t0:
                toa += t0                                        # TOA relativo a t0
            for k, x in zip(_COLS, (toa, pwn, f, bwv, pa, snr, aoa, ch, valid, 255, np.nan, np.nan, -1, 0,
                                    np.nan, 0, 0)):
                cols[k].append(x)
            last_core = True
        elif t == T_EXT and ln >= PDW_EXT.size and last_core:
            cols["ipm"][-1] = PDW_EXT.unpack_from(buf, v)[1]
        elif t == T_PRI and ln >= PDW_PRI.size and last_core:
            pmin, pmax, pcode, pn = PDW_PRI.unpack_from(buf, v)
            cols["pmin"][-1], cols["pmax"][-1], cols["pcode"][-1], cols["pn"][-1] = pmin, pmax, pcode, pn
        elif t == T_FL and ln >= PDW_FL.size and last_core:
            cols["fl"][-1], cols["flc"][-1], cols["flf"][-1] = PDW_FL.unpack_from(buf, v)
        p = v + ln


def read_ngpdw(path: str, progress=None) -> PDWSet:
    """Lee un NG-PDW. Los mensajes cuyos pulsos tienen todos la misma disposición de bloques (lo
    habitual) se leen de golpe con vistas de numpy sobre el fichero mapeado en memoria, sin bucle
    por pulso; el resto, bloque a bloque. ``progress(fracción)`` puede devolver True para abortar.
    """
    mm = np.memmap(path, np.uint8, mode="r")
    try:
        return _read(path, mm, progress)
    finally:
        del mm                                               # todo lo extraído son copias: se libera el fichero


def _read(path: str, mm: np.memmap, progress) -> PDWSet:
    L = mm.size
    raw = memoryview(mm)                                     # rebanadas sin el coste de los objetos memmap
    if L < FILE_HDR.size or bytes(mm[:4]) != FILE_MAGIC:
        raise NGPDWError(f"{os.path.basename(path)} no es un fichero NG-PDW (marca {bytes(mm[:4])!r})")
    head = bytes(mm[:FILE_HDR.size])
    (_, fver, s_start, s_end, esm, lat, lon, alt, fs, iq_flag, am_flag, iq_off, iq_len, am_off, am_len,
     _res, hcrc) = FILE_HDR.unpack_from(head, 0)
    info: dict = {"Tipo": "NG-PDW", "name": os.path.basename(path), "formato": f"NG-PDW v{fver}",
                  "esm_id": esm.split(b"\0", 1)[0].decode("utf-8", "replace"),
                  "esm_lat": lat, "esm_lon": lon, "esm_alt_m": alt, "fs_hz": fs}
    if s_start:
        info["inicio_utc"] = dt.datetime.fromtimestamp(s_start / 1e9, dt.timezone.utc).isoformat()
    if zlib.crc32(head[:FILE_HDR.size - 4]) & 0xFFFFFFFF != hcrc:
        info["aviso_crc_cabecera"] = 1
    pos = max(FILE_HDR.size, iq_off + iq_len if iq_flag else 0, am_off + am_len if am_flag else 0)
    parts: list = []                 # en orden de fichero: ("run", pos0, nmsg, flen, hl, k, sig) o ("cols", dict)
    cols = None
    n_msgs = bad_crc = skipped = n_cdw = 0
    profiles = set()
    step = max(1, L // 200)
    next_report = pos + step
    while pos + 30 <= L:
        h = bytes(raw[pos:pos + 32])
        if h[:2] != b"GN":
            chunk = bytes(raw[pos + 1:min(L, pos + 1 + (1 << 20))])
            nxt = chunk.find(b"GN")
            if nxt < 0:
                if pos + 1 + len(chunk) >= L:
                    break
                skipped += len(chunk)
                pos += len(chunk)
                continue
            skipped += nxt + 1
            pos += nxt + 1
            continue
        magic, ver, mtype, prof, _r, sensor, seq, t0, flen, crc = MSG_HDR.unpack_from(h, 0)
        if flen < 30 or pos + flen > L:
            pos += 2
            skipped += 2
            continue
        body = raw[pos + 30:pos + flen]
        c1 = zlib.crc32(body, zlib.crc32(h[:26] + b"\0\0\0\0")) & 0xFFFFFFFF
        if crc != c1 and crc not in (zlib.crc32(body) & 0xFFFFFFFF,
                                     zlib.crc32(raw[pos + 32:pos + flen]) & 0xFFFFFFFF):
            bad_crc += 1
        n_msgs += 1
        profiles.add(prof)
        hl = _payload_start(raw, pos, flen)
        p, end = pos + hl, pos + flen
        if mtype == 0x02:                                    # CDW_FRAME: eventos NG-CDW (pulpro.io.ngcdw)
            n_cdw += 1
        elif mtype != MSG_CONTROL:
            key = (flen, hl, bytes(raw[p:p + 4]))
            last = parts[-1] if parts else None
            if (last is not None and not isinstance(last, dict) and last[7] == key
                    and last[1] + last[2] * flen == pos):
                parts[-1] = last[:2] + (last[2] + 1,) + last[3:]    # mismo tipo de mensaje: se valida al final
            else:
                sig, R = _tlv_layout(raw, p, end)
                k = (end - p) // R if R else 0
                if sig and k * R == end - p:
                    parts.append(("run", pos, 1, flen, hl, k, sig, key))
                else:
                    if cols is None or not parts or parts[-1] is not cols:
                        cols = {c: [] for c in _COLS}
                        parts.append(cols)
                    _slow_message(raw, p, end, t0, cols)
        pos = end
        if progress and pos >= next_report:
            next_report = pos + step
            if progress(pos / L):
                raise NGPDWError("Lectura cancelada")
    # ------------------------------------------------------------- extracción
    out = {c: [] for c in _COLS}
    for part in parts:
        if isinstance(part, dict):
            for c in _COLS:
                out[c].append(np.asarray(part[c]))
            continue
        _, pos0, nmsg, flen, hl, k, sig, _key = part
        dtp = _layout_dtype(sig)
        rec = np.ndarray((nmsg, k), dtp, buffer=mm, offset=pos0 + hl, strides=(flen, dtp.itemsize))
        if not all(np.all(rec[f"_t{i}"] == t) and np.all(rec[f"_l{i}"] == ln) for i, (t, ln) in enumerate(sig)):
            slow = {c: [] for c in _COLS}                       # disposición irregular: bloque a bloque
            for m in range(nmsg):
                q = pos0 + m * flen
                _slow_message(raw, q + hl, q + flen, int.from_bytes(raw[q + 14:q + 22], "little"), slow)
            for c in _COLS:
                out[c].append(np.asarray(slow[c]))
            del rec
            continue
        t0s = np.ndarray((nmsg,), "<u8", buffer=mm, offset=pos0 + 14, strides=(flen,)).astype(np.int64)
        names = dtp.names
        toa = rec["toa"].astype(np.int64).ravel()
        t0r = np.repeat(t0s, k)
        rel = (t0r > 0) & (toa < t0r // 2)
        if rel.any():
            toa = np.where(rel, toa + t0r, toa)
        n = toa.size
        g = lambda f, d, fill: (rec[f].ravel().astype(d) if f in names else np.full(n, fill, d))
        for c, arr in (("toa_ns", toa), ("pw_ns", g("pw", np.float64, 0)), ("pf", g("f", np.float32, np.nan)),
                       ("bw", g("bw", np.float32, np.nan)), ("pa", g("pa", np.float32, np.nan)),
                       ("snr", g("snr", np.float32, np.nan)), ("aoa", g("aoa", np.float32, np.nan)),
                       ("chan", g("ch", np.float32, 0)), ("valid", g("valid", np.uint8, 1)),
                       ("ipm", g("ipm", np.float32, 255)), ("pmin", g("pmin", np.float32, np.nan)),
                       ("pmax", g("pmax", np.float32, np.nan)), ("pcode", g("pcode", np.float32, -1)),
                       ("pn", g("pn", np.float32, 0)), ("fl", g("fl", np.float32, np.nan)),
                       ("flc", g("flc", np.float32, 0)), ("flf", g("flf", np.float32, 0))):
            if c == "pcode" and "pcode" not in names:
                arr = np.full(n, -1, np.float32)
            out[c].append(arr)
        del rec
    raw.release()
    cat = {c: (np.concatenate(v) if v else np.empty(0)) for c, v in out.items()}
    n = cat["toa_ns"].size
    if n == 0:
        raise NGPDWError("El fichero NG-PDW no contiene pulsos (PDW_CORE)"
                         + (f"; lleva {n_cdw} mensajes NG-CDW: ábralo en «Análisis señales LPI › Visor NG-CDW»"
                            if n_cdw else ""))
    toa_ns = cat["toa_ns"].astype(np.int64)
    ipm = cat["ipm"].astype(np.float32)
    origin = int(s_start) if 0 < s_start <= int(toa_ns.min()) else int(toa_ns.min())
    f32 = lambda a: np.asarray(a, np.float32)
    data = {
        "toa": (toa_ns - origin) / 1e3,
        "pw": f32(cat["pw_ns"] / 1e3),
        "pf": f32(cat["pf"]),
        "pbw": f32(cat["bw"]),
        "pa": f32(dbm_to_volts(cat["pa"])),
        "snr": f32(cat["snr"]),
        "aoa": f32(cat["aoa"]),
        "chan": f32(cat["chan"]),
    }
    from pulpro.core import tmt
    mop, ttc = tmt.from_file(ipm, fver)
    data["mop"] = mop.astype(np.float32)
    if ttc is not None and np.isfinite(ttc).any():
        data["ttc"] = np.nan_to_num(ttc, nan=-1).astype(np.float32)
    fl = f32(cat["fl"])
    if np.isfinite(fl).any():
        data.update(pri_fl=fl, pri_fl_conf=f32(cat["flc"] / 100.0), pri_fl_flags=f32(cat["flf"]))
        info["pulsos_con_pri_first_look"] = int(np.isfinite(fl).sum())
    pcode = f32(cat["pcode"])
    if (pcode >= 0).any():
        data.update(pri_min=f32(cat["pmin"]), pri_max=f32(cat["pmax"]), pri_tipo=pcode, pri_n=f32(cat["pn"]))
        info["pulsos_con_pri_precalculado"] = int((pcode >= 0).sum())
    if np.all(data["chan"] == 0):
        del data["chan"]
    if np.all(np.isnan(data["mop"])):
        del data["mop"]
    else:
        data["mop"] = np.nan_to_num(data["mop"], nan=-1).astype(np.float32)
    valid = cat["valid"]
    ext = external_signal(path, _res)
    if ext:
        iq_flag, am_flag = ext[1], ext[2]
    if iq_flag or am_flag:
        where = (f"en el fichero aparte {os.path.basename(ext[0])}"
                 + ("" if os.path.isfile(ext[0]) else " (NO ENCONTRADO)") if ext else "en el propio fichero")
        info["senal"] = ({1: "I", 2: "Q", 3: "I+Q"}.get(iq_flag, "") + (" + " if iq_flag and am_flag else "")
                         + ("AM" if am_flag else "") + f" segmentada {where}, {fs / 1e6:g} MHz")
        if ext:
            info["senal_fichero"] = ext[0]
    info.update(Nseg=n, t0_utc_ns=origin, mensajes=n_msgs, perfiles="".join(
        k for k, v in PROFILES.items() if v in profiles), pulsos_invalidos=int(np.count_nonzero(valid == 0)),
        mensajes_crc_erroneo=bad_crc, bytes_descartados=skipped)
    if n_cdw:
        info["mensajes_ng_cdw"] = n_cdw
    if np.any(np.diff(data["toa"]) < 0):
        order = np.argsort(data["toa"], kind="stable")
        data = {k: v[order] for k, v in data.items()}
        info["_reordenado"] = True
    return PDWSet(data=data, info=info, source=os.path.abspath(path))
