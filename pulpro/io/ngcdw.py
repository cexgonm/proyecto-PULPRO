"""Ficheros NG-CDW: descriptores de señales continuas y LPI (especificación unificada, revisión 3).

NG-CDW (Next-Generation Continuous Descriptor Word) describe las señales de ciclo de trabajo
≥ 40 % (FMCW, CW modulada, LPI) con un evento por chirp o por ventana. Usa el mismo contenedor
que NG-PDW (cabecera de fichero NGFL de 182 B + mensajes con cabecera de 32 B y bloques TLV); los
eventos van en mensajes ``msg_type`` = 0x02 CDW_FRAME, hasta 256 por mensaje::

    0x0201 CDW_TEMP        (40 B) <QIIIIffff  toa_ns · chirp_duration_ns · bri_ns · burst_id ·
                                              chirp_id · aoa_deg · aoa_confidence · pa_dbm · snr_db
    0x0202 CDW_FREQ_MOD    (22 B) <fffffBB    f_start · f_stop · bandwidth (MHz) · slope (MHz/µs) ·
                                              slope_deviation_pct · waveform_type · submodulation
    0x0203 CDW_PHASE       (16 B) <ffff       phase_0 · phase_noise_rms · coherence · chirp_to_chirp (º)
    0x0204 CDW_FINGERPRINT (38 B) <32sfBB     SHA-256 · pattern_similarity · emitter_class · anomaly_flag
    0x0205 CDW_DRFM         (5 B) <Bf         drfm_reconstructible · tx_replica_error_db
    0x0206 CDW_STEP_LIST   (4·N)  f32[]       frecuencias de los escalones (MHz)
    0x0207 CDW_IF_LAW      (6+4N) <Hf f32[n]  ley de frecuencia instantánea (MHz) cada dt_ns
    0x0208 CDW_PHASE_JUMPS (8·N)  (u32, f32)  saltos de fase: instante (ns desde toa) y salto (º)

Perfiles (especificación, apartado «Perfiles A, B y C»): B lleva CDW_TEMP + CDW_FREQ_MOD; C
añade CDW_PHASE y, cuando existen, CDW_FINGERPRINT, CDW_DRFM y los bloques de longitud variable.

El primer mensaje es de control: CONTROL_PROFILE (0x0401) y SESSION_METADATA (0x0404, JSON
UTF-8). Las claves ``signal_*`` las añade PULPRO para enlazar los eventos con la grabación
continua de la que salen (la especificación manda ignorar las claves desconocidas):
``signal_file`` (nombre del fichero, junto al NG-CDW), ``signal_fs_hz``, ``signal_rf_hz``,
``signal_if_hz`` y ``signal_t0_ns`` (instante UTC de la muestra 0; 0 = desconocido).

Mejora de PULPRO: la extensión ``.ngcdw``. La especificación solo define ``.ngpdw`` para el
contenedor; un fichero NG-CDW es un contenedor NGFL normal y este lector acepta también un
``.ngpdw`` que lleve mensajes CDW_FRAME junto a los de pulsos.
"""
from __future__ import annotations

import json
import os
import struct
import zlib
from dataclasses import dataclass, field

import numpy as np

from pulpro.io.ngpdw import (FILE_HDR, FILE_MAGIC, FILE_VERSION, MSG_CONTROL, MSG_HDR, MSG_HDR_LEN, MSG_MAGIC,
                             PROFILES, T_CTRL_PROFILE, TLV, _crc, _payload_start)

CDW_EXT = ".ngcdw"
CDW_FILTER = "NG-CDW (*.ngcdw *.ngpdw *.ngf *.ng);;Todos (*)"
MSG_CDW = 0x02
T_TEMP, T_FREQ, T_PHASE, T_FP, T_DRFM, T_STEPS, T_IFLAW, T_JUMPS = range(0x0201, 0x0209)
T_SESSION = 0x0404
CDW_TEMP = struct.Struct("<QIIIIffff")                           # 40 B
CDW_FREQ = struct.Struct("<fffffBB")                             # 22 B
CDW_PHASE = struct.Struct("<ffff")                               # 16 B
CDW_FP = struct.Struct("<32sfBB")                                # 38 B
CDW_DRFM = struct.Struct("<Bf")                                  # 5 B
IFLAW_HDR = struct.Struct("<Hf")                                 # 6 B + f32[n]
JUMP = np.dtype([("t", "<u4"), ("deg", "<f4")])

WAVEFORMS = {0: "CW", 1: "FMCW lineal (rampa)", 2: "FMCW triangular", 3: "FMCW sinusoidal", 4: "Stepped-FM",
             5: "NLFM", 6: "Costas", 7: "BPSK (código de fase)", 8: "Polifásico (Frank, P1–P4)",
             9: "Chirp híbrido"}
SUBMODS = {0: "Ninguna", 1: "PRN", 2: "Random-Slope", 3: "Random-Burst-Length", 4: "Multi-tone",
           5: "Spread-spectrum"}

# Columnas de un CDWSet (NaN o −1 = el bloque no viene en el evento)
COLS = {"toa_ns": np.int64, "dur_ns": np.float64, "bri_ns": np.float64, "burst_id": np.int64,
        "chirp_id": np.int64, "aoa_deg": np.float32, "aoa_conf": np.float32, "pa_dbm": np.float32,
        "snr_db": np.float32, "f_start": np.float64, "f_stop": np.float64, "bw": np.float64,
        "slope": np.float64, "slope_dev": np.float32, "waveform": np.int16, "submod": np.int16,
        "phase0": np.float32, "phase_noise": np.float32, "coherence": np.float32, "c2c": np.float32,
        "similarity": np.float32, "emitter_class": np.int16, "anomaly": np.int16,
        "drfm": np.int16, "drfm_err_db": np.float32}
DEFAULTS = {"toa_ns": 0, "dur_ns": 0.0, "bri_ns": 0.0, "burst_id": 0, "chirp_id": 0, "waveform": -1,
            "submod": 0, "emitter_class": -1, "anomaly": -1, "drfm": -1}
LABELS = {"toa_ns": "TOA (ns)", "dur_ns": "Duración (ns)", "bri_ns": "BRI (ns)", "burst_id": "Burst",
          "chirp_id": "Chirp", "aoa_deg": "AOA (º)", "aoa_conf": "Conf. AOA", "pa_dbm": "PA (dBm)",
          "snr_db": "SNR (dB)", "f_start": "F inicial (MHz)", "f_stop": "F final (MHz)", "bw": "Ancho (MHz)",
          "slope": "Pendiente (MHz/µs)", "slope_dev": "Desv. pendiente (%)", "waveform": "Forma de onda",
          "submod": "Submodulación", "phase0": "Fase inicial (º)", "phase_noise": "Ruido de fase (º rms)",
          "coherence": "Coherencia", "c2c": "Fase chirp a chirp (º)", "similarity": "Similitud",
          "emitter_class": "Clase", "anomaly": "Anomalía", "drfm": "DRFM", "drfm_err_db": "Error réplica (dB)"}


class NGCDWError(ValueError):
    pass


def _default(c):
    return DEFAULTS.get(c, np.nan)


@dataclass
class CDWSet:
    """Eventos NG-CDW en columnas (``data``) y, por evento, los bloques de longitud variable
    (``extra[i]``: ``steps`` f32 MHz, ``if_law`` (dt_ns, f MHz), ``jumps`` array JUMP, ``hash`` bytes)."""
    data: dict = field(default_factory=dict)
    extra: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)
    source: str = ""

    def __len__(self) -> int:
        return int(self.data["toa_ns"].size) if "toa_ns" in self.data else 0

    @classmethod
    def from_rows(cls, rows: list[dict], meta: dict | None = None, info: dict | None = None) -> "CDWSet":
        data = {c: np.array([r.get(c, _default(c)) for r in rows], dtype=t) for c, t in COLS.items()}
        extra = [{k: r[k] for k in ("steps", "if_law", "jumps", "hash") if r.get(k) is not None} for r in rows]
        return cls(data, extra, dict(meta or {}), dict(info or {}))

    def t_s(self) -> np.ndarray:
        """TOA en segundos desde la muestra 0 de la grabación (o desde el primer evento)."""
        t0 = int(self.meta.get("signal_t0_ns") or 0)
        if not t0 and len(self) and int(self.data["toa_ns"].min()) > 10 ** 15:      # TOA en UTC
            t0 = int(self.data["toa_ns"].min())
        return (self.data["toa_ns"] - t0) / 1e9

    def describe(self) -> str:
        n = len(self)
        if n == 0:
            return "Sin eventos"
        wf = self.data["waveform"]
        kinds = ", ".join(f"{WAVEFORMS.get(int(k), f'tipo {k}')}: {int(np.sum(wf == k))}"
                          for k in np.unique(wf) if k >= 0)
        t = self.t_s()
        return (f"{n} eventos en {int(np.unique(self.data['burst_id']).size)} burst(s), "
                f"{t.min():.6f}–{t.max() + self.data['dur_ns'][-1] / 1e9:.6f} s · {kinds or 'sin FREQ_MOD'}")

    def subset(self, idx) -> "CDWSet":
        idx = np.asarray(idx)
        return CDWSet({k: v[idx] for k, v in self.data.items()}, [self.extra[i] for i in np.arange(len(self))[idx]],
                      dict(self.meta), dict(self.info), self.source)


# ====================================================================== escritura
def write_ngcdw(path: str, cdw: CDWSet, profile: str = "B", sensor_id: int = 1, esm_id: str = "PULPRO",
                per_frame: int = 256) -> str:
    """Graba los eventos en un fichero NG-CDW (perfil B o C). Devuelve la ruta escrita."""
    n = len(cdw)
    if n == 0:
        raise NGCDWError("No hay eventos NG-CDW que grabar")
    prof = PROFILES.get(profile.upper(), 2)
    if prof < 2:
        raise NGCDWError("NG-CDW se graba en los perfiles B y C (la especificación no lo define en el A)")
    if not os.path.splitext(path)[1]:
        path += CDW_EXT
    d = cdw.data
    g = lambda c: d.get(c, np.full(n, _default(c)))
    toa = np.asarray(g("toa_ns"), np.int64)
    u32 = lambda a: np.clip(np.round(np.nan_to_num(np.asarray(a, float))), 0, 2 ** 32 - 1).astype(np.int64)
    dur, bri, burst, chirp = u32(g("dur_ns")), u32(g("bri_ns")), u32(g("burst_id")), u32(g("chirp_id"))
    f32 = lambda c: np.asarray(g(c), float)
    aoa, aoac, pa, snr = f32("aoa_deg"), f32("aoa_conf"), f32("pa_dbm"), f32("snr_db")
    fs_, fe, bw, sl, sd = f32("f_start"), f32("f_stop"), f32("bw"), f32("slope"), f32("slope_dev")
    wf, sm = np.asarray(g("waveform"), int), np.asarray(g("submod"), int)
    ph = [f32(c) for c in ("phase0", "phase_noise", "coherence", "c2c")]
    sim, ecl, ano = f32("similarity"), np.asarray(g("emitter_class"), int), np.asarray(g("anomaly"), int)
    drfm, derr = np.asarray(g("drfm"), int), f32("drfm_err_db")
    extra = cdw.extra if len(cdw.extra) == n else [{} for _ in range(n)]
    seq = 0

    def message(mtype: int, t0_ns: int, payload: bytes) -> bytes:
        nonlocal seq
        hdr = bytearray(MSG_HDR.pack(MSG_MAGIC, 1, mtype, prof, 0, sensor_id, seq & 0xFFFFFFFF, t0_ns,
                                     MSG_HDR_LEN + len(payload), 0)) + b"\0\0"
        msg = hdr + payload
        msg[26:30] = struct.pack("<I", _crc(msg))
        seq += 1
        return bytes(msg)

    tlv = lambda t, b: TLV.pack(t, len(b)) + b
    meta = dict(cdw.meta)
    meta.setdefault("software", "PULPRO")
    js = json.dumps(meta, ensure_ascii=False, default=float).encode("utf-8")
    if len(js) > 0xFFFF - 64:
        raise NGCDWError("SESSION_METADATA no cabe en un bloque TLV (64 KiB)")
    t_first = int(toa.min())
    out = bytearray(FILE_HDR.size)
    out += message(MSG_CONTROL, t_first, tlv(T_CTRL_PROFILE, bytes([prof])) + tlv(T_SESSION, js))
    for a in range(0, n, per_frame):
        parts = []
        for i in range(a, min(n, a + per_frame)):
            parts.append(tlv(T_TEMP, CDW_TEMP.pack(int(toa[i]), int(dur[i]), int(bri[i]), int(burst[i]),
                                                   int(chirp[i]), aoa[i], aoac[i], pa[i], snr[i])))
            if wf[i] >= 0:
                parts.append(tlv(T_FREQ, CDW_FREQ.pack(fs_[i], fe[i], bw[i], sl[i], sd[i], wf[i] & 0xFF,
                                                       sm[i] & 0xFF)))
            if prof < 3:
                continue
            if np.isfinite(ph[0][i]):
                parts.append(tlv(T_PHASE, CDW_PHASE.pack(*(float(p[i]) for p in ph))))
            e = extra[i]
            if e.get("hash") is not None:
                parts.append(tlv(T_FP, CDW_FP.pack(bytes(e["hash"])[:32].ljust(32, b"\0"), sim[i],
                                                   max(ecl[i], 0) & 0xFF, max(ano[i], 0) & 0xFF)))
            if drfm[i] >= 0:
                parts.append(tlv(T_DRFM, CDW_DRFM.pack(drfm[i] & 0xFF, derr[i])))
            if e.get("steps") is not None and len(e["steps"]):
                parts.append(tlv(T_STEPS, np.asarray(e["steps"], "<f4")[:16000].tobytes()))
            if e.get("if_law") is not None:
                dt_ns, fl = e["if_law"]
                fl = np.asarray(fl, "<f4")[:16000]
                parts.append(tlv(T_IFLAW, IFLAW_HDR.pack(fl.size, float(dt_ns)) + fl.tobytes()))
            if e.get("jumps") is not None and len(e["jumps"]):
                parts.append(tlv(T_JUMPS, np.asarray(e["jumps"], JUMP)[:8000].tobytes()))
        out += message(MSG_CDW, int(toa[a]), b"".join(parts))
    esm = str(esm_id).encode("utf-8")[:31].ljust(32, b"\0")
    end_ns = int(toa.max() + dur[int(np.argmax(toa))])
    hdr = FILE_HDR.pack(FILE_MAGIC, FILE_VERSION, int(meta.get("signal_t0_ns") or 0) or t_first, end_ns, esm,
                        0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, b"\0" * 64, 0)
    out[:FILE_HDR.size] = hdr[:-4] + struct.pack("<I", zlib.crc32(hdr[:-4]) & 0xFFFFFFFF)
    with open(path, "wb") as fh:
        fh.write(out)
    return path


# ======================================================================= lectura
def count_cdw_messages(buf) -> int:
    """Nº de mensajes CDW_FRAME de un contenedor NGFL (para avisar al abrirlo como NG-PDW)."""
    pos, L, k = FILE_HDR.size, len(buf), 0
    while pos + 30 <= L:
        if bytes(buf[pos:pos + 2]) != b"GN":
            nxt = bytes(buf[pos + 1:]).find(b"GN")
            if nxt < 0:
                break
            pos += nxt + 1
            continue
        mtype, flen = buf[pos + 3], int.from_bytes(bytes(buf[pos + 22:pos + 26]), "little")
        if flen < 30 or pos + flen > L:
            pos += 2
            continue
        k += mtype == MSG_CDW
        pos += flen
    return k


def read_ngcdw(path: str, progress=None) -> CDWSet:
    """Lee los eventos NG-CDW de un contenedor NGFL (.ngcdw o .ngpdw con mensajes CDW_FRAME)."""
    with open(path, "rb") as fh:
        buf = fh.read()
    L = len(buf)
    if L < FILE_HDR.size or buf[:4] != FILE_MAGIC:
        raise NGCDWError(f"{os.path.basename(path)} no es un fichero NG-CDW (marca {buf[:4]!r})")
    h = FILE_HDR.unpack_from(buf, 0)
    fver, s_start, esm = h[1], h[2], h[4]
    iq_flag, am_flag, iq_off, iq_len, am_off, am_len = h[9], h[10], h[11], h[12], h[13], h[14]
    info = {"Tipo": "NG-CDW", "name": os.path.basename(path), "formato": f"NG-CDW (contenedor NGFL v{fver})",
            "esm_id": esm.split(b"\0", 1)[0].decode("utf-8", "replace")}
    if zlib.crc32(buf[:FILE_HDR.size - 4]) & 0xFFFFFFFF != h[-1]:
        info["aviso_crc_cabecera"] = 1
    pos = max(FILE_HDR.size, iq_off + iq_len if iq_flag else 0, am_off + am_len if am_flag else 0)
    rows: list[dict] = []
    meta: dict = {}
    n_msg = bad_crc = n_pdw = 0
    profiles = set()
    step, nxt_rep = max(1, L // 100), pos
    while pos + 30 <= L:
        if buf[pos:pos + 2] != b"GN":
            k = buf.find(b"GN", pos + 1)
            if k < 0:
                break
            pos = k
            continue
        _m, _v, mtype, prof, _r, _sensor, _seq, _t0, flen, crc = MSG_HDR.unpack_from(buf, pos)
        if flen < 30 or pos + flen > L:
            pos += 2
            continue
        if crc != _crc(bytearray(buf[pos:pos + flen])):
            bad_crc += 1
        n_msg += 1
        profiles.add(prof)
        p, end = pos + _payload_start(buf, pos, flen), pos + flen
        if mtype == 0x01:
            n_pdw += 1
        cur = None
        while p + 4 <= end and mtype in (MSG_CDW, MSG_CONTROL):
            t, ln = TLV.unpack_from(buf, p)
            v = p + 4
            if v + ln > end:
                break
            b = buf[v:v + ln]
            if t == T_SESSION:
                try:
                    meta.update(json.loads(b.decode("utf-8")))
                except (ValueError, UnicodeDecodeError):
                    info["aviso_session_metadata"] = "JSON no válido"
            elif t == T_TEMP and ln >= CDW_TEMP.size:
                cur = dict(zip(("toa_ns", "dur_ns", "bri_ns", "burst_id", "chirp_id", "aoa_deg", "aoa_conf",
                                "pa_dbm", "snr_db"), CDW_TEMP.unpack_from(b)))
                rows.append(cur)
            elif cur is None:
                pass                                         # bloque de evento sin CDW_TEMP delante: se salta
            elif t == T_FREQ and ln >= CDW_FREQ.size:
                cur.update(zip(("f_start", "f_stop", "bw", "slope", "slope_dev", "waveform", "submod"),
                               CDW_FREQ.unpack_from(b)))
            elif t == T_PHASE and ln >= CDW_PHASE.size:
                cur.update(zip(("phase0", "phase_noise", "coherence", "c2c"), CDW_PHASE.unpack_from(b)))
            elif t == T_FP and ln >= CDW_FP.size:
                hsh, cur["similarity"], cur["emitter_class"], cur["anomaly"] = CDW_FP.unpack_from(b)
                cur["hash"] = hsh
            elif t == T_DRFM and ln >= CDW_DRFM.size:
                cur["drfm"], cur["drfm_err_db"] = CDW_DRFM.unpack_from(b)
            elif t == T_STEPS:
                cur["steps"] = np.frombuffer(b[:ln // 4 * 4], "<f4").astype(float)
            elif t == T_IFLAW and ln >= IFLAW_HDR.size:
                k, dt_ns = IFLAW_HDR.unpack_from(b)
                k = min(k, (ln - IFLAW_HDR.size) // 4)
                cur["if_law"] = (dt_ns, np.frombuffer(b[IFLAW_HDR.size:IFLAW_HDR.size + 4 * k], "<f4").astype(float))
            elif t == T_JUMPS:
                cur["jumps"] = np.frombuffer(b[:ln // 8 * 8], JUMP).copy()
            p = v + ln
        pos = end
        if progress and pos >= nxt_rep:
            nxt_rep = pos + step
            if progress(pos / L):
                raise NGCDWError("Lectura cancelada")
    if not rows:
        raise NGCDWError(f"{os.path.basename(path)} no contiene eventos NG-CDW (CDW_TEMP)"
                         + (f"; lleva {n_pdw} mensajes de pulsos: ábralo como NG-PDW" if n_pdw else ""))
    info.update(eventos=len(rows), mensajes=n_msg, mensajes_crc_erroneo=bad_crc,
                perfiles="".join(k for k, v in PROFILES.items() if v in profiles))
    if n_pdw:
        info["mensajes_pdw"] = n_pdw
    if s_start:
        info["inicio_ns"] = int(s_start)
    s = CDWSet.from_rows(rows, meta, info)
    s.source = os.path.abspath(path)
    o = np.argsort(s.data["toa_ns"], kind="stable")
    if np.any(o != np.arange(o.size)):
        s = s.subset(o)
    return s


def signal_path(cdw: CDWSet) -> str | None:
    """Grabación continua de la que salen los eventos (SESSION_METADATA.signal_file), si existe."""
    name = cdw.meta.get("signal_file")
    if not name:
        return None
    for cand in (os.path.join(os.path.dirname(cdw.source or "."), os.path.basename(name)), name):
        if os.path.isfile(cand):
            return cand
    return None


def to_csv(cdw: CDWSet, path: str) -> None:
    cols = [c for c in COLS if c in cdw.data]
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(";".join(LABELS[c] for c in cols) + ";Forma de onda (nombre)\n")
        for i in range(len(cdw)):
            vals = [cdw.data[c][i] for c in cols]
            fh.write(";".join("" if (isinstance(v, float) and not np.isfinite(v)) else f"{v:.9g}"
                              if isinstance(v, (float, np.floating)) else str(v) for v in vals)
                     + ";" + WAVEFORMS.get(int(cdw.data["waveform"][i]), "") + "\n")
