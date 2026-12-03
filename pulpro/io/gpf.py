"""Lectura de ficheros de descriptores GPF 1.0 y 2.0 (formato obtenido por ingeniería inversa).

Ver ``docs/FORMATO_GPF.md``. Resumen:

======  =============  ========  ========  =====================================
Versión Orden bytes    Cabecera  Registro  Origen según el .mcm convertido
======  =============  ========  ========  =====================================
1.0     little-endian  456 B     80 B      'DAS'      (marca ``FPG.UAEJ``)
2.0     big-endian     444 B     56 B      'TECNOBIT' (marca ``.GPFJEAU``)
======  =============  ========  ========  =====================================

Se devuelven las unidades de SITRADISER: toa µs (relativo al primer pulso),
pf MHz, pw µs, aoa grados, pa en voltios sobre 50 Ω (como los .mcm
convertidos). Además: ``snr`` no existe en GPF; ``pbw`` = ancho de banda
intrapulso (MHz) e ``imod`` = código de modulación del receptor (deducidos,
sin confirmar por el fabricante). La PA en dBm y los datos de cabecera van en
``info``.
"""
from __future__ import annotations

import datetime as dt
import os

import numpy as np

from pulpro.core.pdw import PDWSet

MAGIC_V1 = b"FPG.UAEJ"
MAGIC_V2 = b".GPFJEAU"


class GPFError(ValueError):
    pass


def dbm_to_volts(dbm: np.ndarray) -> np.ndarray:
    """Tensión sobre 50 Ω, igual que los .mcm convertidos: √(50 · 10^((dBm − 30)/10))."""
    return np.sqrt(50.0 * 10 ** ((np.asarray(dbm, dtype=float) - 30) / 10))


def volts_to_dbm(v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        out = 10 * np.log10(v ** 2 / 50.0) + 30
    out[~np.isfinite(out)] = np.nan
    return out


def gpf_version(path: str) -> str | None:
    with open(path, "rb") as fh:
        m = fh.read(8)
    return {MAGIC_V1: "1.0", MAGIC_V2: "2.0"}.get(m)


def _text(b: bytes) -> str:
    return b.split(b"\x00", 1)[0].decode("latin-1", "replace").strip()


def _fields(rec: np.ndarray, off: int, dtype: str) -> np.ndarray:
    size = np.dtype(dtype).itemsize
    return np.frombuffer(np.ascontiguousarray(rec[:, off:off + size]).tobytes(), dtype)


def read_gpf(path: str) -> PDWSet:
    b = open(path, "rb").read()
    ver = {MAGIC_V1: "1.0", MAGIC_V2: "2.0"}.get(b[:8])
    if ver is None:
        raise GPFError(f"{os.path.basename(path)} no es un fichero GPF (marca {b[:8]!r})")
    info: dict = {"Tipo": "GPF " + ver, "name": os.path.basename(path), "formato": f"GPF {ver}"}
    if ver == "1.0":
        n = int.from_bytes(b[0x28:0x2C], "little")
        H, R = 456, 80
        if len(b) != H + n * R:
            H = len(b) - n * R
            if H < 0x100:
                raise GPFError(f"Tamaño inesperado: {len(b)} bytes para {n} pulsos")
        rec = np.frombuffer(b, np.uint8, count=n * R, offset=H).reshape(n, R)
        pf = _fields(rec, 0, "<u8") / 1e6
        pw = _fields(rec, 8, "<u4") / 1e3
        toa_ns = _fields(rec, 16, "<u8").astype(np.int64)
        aoa = _fields(rec, 22, "<u4") / 65536.0
        pa_dbm = _fields(rec, 44, "<i2") / 100.0
        flag = _fields(rec, 48, "<u2")
        bw = _fields(rec, 68, "<u2").astype(float)
        imod = _fields(rec, 70, "<u2").astype(float)
        start = int.from_bytes(b[0x80:0x84], "little")
        info.update(inicio_utc=dt.datetime.fromtimestamp(start, dt.timezone.utc).isoformat(),
                    serie=_text(b[0x40:0x80]), descripcion=_text(b[0xB4:0xC4]),
                    receptor=_text(b[0xC4:0x1C0]),
                    pulsos_con_modulacion=int(np.count_nonzero(flag == 33)))
        t0_ns = start * 1_000_000_000
    else:
        n = int.from_bytes(b[0x20:0x24], "big")
        H, R = 444, 56
        if len(b) != H + n * R:
            H = len(b) - n * R
            if H < 0x100:
                raise GPFError(f"Tamaño inesperado: {len(b)} bytes para {n} pulsos")
        rec = np.frombuffer(b, np.uint8, count=n * R, offset=H).reshape(n, R)
        pf = _fields(rec, 4, ">u4") / 1e6
        pw = _fields(rec, 8, ">u4") / 1e3
        toa_ns = _fields(rec, 12, ">u8").astype(np.int64)
        aoa = _fields(rec, 20, ">u2") * 360.0 / 65536.0
        pa_dbm = _fields(rec, 22, ">i2") / 100.0
        bw = _fields(rec, 48, ">u2").astype(float)
        imod = _fields(rec, 50, ">u2").astype(float)
        start_ms = int.from_bytes(b[0x30:0x38], "big")
        info.update(inicio_utc=dt.datetime.fromtimestamp(start_ms / 1000, dt.timezone.utc).isoformat(),
                    equipo=f"0x{int.from_bytes(b[0x18:0x1C], 'big'):08X}")
        t0_ns = start_ms * 1_000_000
    if n == 0:
        raise GPFError("El fichero GPF no contiene pulsos")
    info.update(Nseg=n, toa0_ns=int(toa_ns[0]), t0_utc_ns=int(t0_ns + toa_ns[0]),
                pa_unidades="V sobre 50 ohm (dBm en el GPF)")
    data = {
        "toa": (toa_ns - toa_ns[0]) / 1e3,
        "pa": dbm_to_volts(pa_dbm),
        "pw": pw,
        "pf": pf,
        "aoa": aoa,
        "pbw": bw,
        "imod": imod,
    }
    order = np.argsort(data["toa"], kind="stable")
    if np.any(order != np.arange(n)):
        data = {k: v[order] for k, v in data.items()}
        info["_reordenado"] = True
    return PDWSet(data=data, info=info, source=os.path.abspath(path))
