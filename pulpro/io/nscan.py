"""Familia de ficheros INDRA con cabecera «SCAN CABECERA…»: SCAN/SCATER (.nscan, .pscan, elint-XX),
Aldebarán moderno (.ald), alertadores ALR-400 (sin extensión) y variantes (.scater, .inter_gesta…).
Leídos en SITRADISER por Prepscan (scan_pars.m, scan_prep.m) y PrepScater (scater_inter_*, scater_intra_*).

Todos comparten la cabecera de 4096 bytes; el formato se reconoce por el contenido, no por la
extensión (antes había que renombrar los ficheros a .nscan o .pscan). La palabra de 32 bits en
el byte 152 indica la clase: 1 = pulsos (descriptores), 2 = muestras intrapulso.

Fichero de pulsos (clase 1):

Cabecera de 4096 bytes (big-endian) que empieza por «SCAN CABECERA FICHERO DE PULSOS»
y registros de 36 bytes::

    toa  float64  µs (contador de 32 bits × resolución: da la vuelta cada 2³²·res_toa ns)
    pa   float32  dBm
    —    float32  (reservado)
    pf   float32  MHz
    pw   float32  µs
    aoa  float32  grados
    flags uint32  bit1 CW · bit2 modulación (FMOP) · bit3 AOA · bit4 PF · bit5 PA
    —    uint32

Correcciones respecto a scan_prep.m: el TOA se desenrolla con el periodo real del
contador (2³² × resolución) en vez del «offset» del original, y la PA se convierte
igual para todos los pulsos (el original dejaba el primero en dBm y los demás como
1 + dBm/100). Aquí la PA pasa a voltios sobre 50 Ω, como en los demás formatos.
"""
from __future__ import annotations

import datetime as dt
import os
import struct

import numpy as np

from pulpro.core.pdw import PDWSet
from pulpro.io.gpf import dbm_to_volts

MAGIC = b"SCAN CABECERA"
HEADER = 4096
REC = 36
SENSORS = {1: "Sensor de exploración SCAN", 2: "Sensor de análisis SCAN", 3: "NCP SCAN", 4: "AAG",
           5: "RXD pulsos", 6: "RXD detecciones", 7: "PULSOS_DET_05_2", 8: "PULSOS_DET_RDE",
           9: "PULSOS_MON_RDE", 10: "IP_RDA_4", 11: "IP_RDE_11", 12: "IP_MRM_RDA"}
CLASES = {1: "Pulsos", 2: "Muestras intrapulso"}
TIPOS = {1: "Captura", 2: "Resultado de análisis"}
POLARIZACION = {0: "Sin datos", 1: "Horizontal", 2: "Vertical", 3: "Circular derecha", 4: "Circular izquierda"}
INDRA_EXTS = (".nscan", ".pscan", ".ald", ".scater", ".inter_scater", ".intra_scater", ".inter_gesta",
              ".intra_gesta", ".ip2")


def indra_class(path: str) -> int | None:
    """Clase del fichero INDRA (1 pulsos, 2 muestras intrapulso) o None si no es de la familia."""
    with open(path, "rb") as fh:
        head = fh.read(156)
    if not head.startswith(MAGIC) or len(head) < 156:
        return None
    c = struct.unpack_from(">I", head, 152)[0]
    return c if c in CLASES else 1                      # ficheros SCAN antiguos: siempre pulsos


def read_indra_intra(path: str) -> tuple[np.ndarray, float, dict]:
    """Muestras de un pulso en un fichero INDRA de clase 2 (scater_intra_prep.m).

    Señal real de FI a Fm/4 en ``uint8`` desde el byte 4096. Devuelve la señal analítica
    bajada a 0 Hz y diezmada ×2, su frecuencia de muestreo (MHz) y la cabecera.
    """
    b = open(path, "rb").read()
    if indra_class(path) != 2:
        raise ValueError(f"{os.path.basename(path)} no es un fichero INDRA de muestras intrapulso")
    nsamp = struct.unpack_from(">i", b, 32)[0]
    fm = struct.unpack_from(">f", b, 68)[0]
    x = np.frombuffer(b, np.uint8, count=min(nsamp, len(b) - HEADER), offset=HEADER).astype(float)
    x = (x - x.mean()) / 128
    from scipy.signal import hilbert
    s = hilbert(x) * np.exp(-2j * np.pi / 4 * np.arange(1, x.size + 1))
    info = {"name": os.path.basename(path), "muestras": nsamp, "Fm_MHz": fm,
            "sensor": SENSORS.get(struct.unpack_from(">I", b, 84)[0], "")}
    return s[0::2], fm / 2, info


def is_nscan(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(MAGIC)) == MAGIC


def read_nscan(path: str) -> PDWSet:
    b = open(path, "rb").read()
    if not b.startswith(MAGIC):
        raise ValueError(f"{os.path.basename(path)} no es un fichero INDRA (SCAN)")
    if indra_class(path) == 2:
        raise ValueError(f"{os.path.basename(path)} es un fichero INDRA de muestras intrapulso, no de pulsos: "
                         "ábralo desde Preprocesado → Muestras intrapulso INDRA")
    u = lambda off: struct.unpack_from(">I", b, off)[0]
    i = lambda off: struct.unpack_from(">i", b, off)[0]
    n_hdr = i(32)
    res_toa_ns = i(44) or 1
    sensor = u(84)
    t_ini = [u(88 + 4 * k) for k in range(6)]
    t_fin = [u(112 + 4 * k) for k in range(6)]
    lname = u(164)
    name = b[168:168 + min(lname, 32)].decode("latin-1", "replace")
    tipo = TIPOS.get(u(148), "")
    lpad = min(u(200), 32) if len(b) > 236 else 0
    padre = b[204:204 + lpad].decode("latin-1", "replace").strip(" \x00")
    fr = struct.unpack_from(">6f", b, 236)
    n = (len(b) - HEADER) // REC
    rec = np.frombuffer(b, np.uint8, count=n * REC, offset=HEADER).reshape(n, REC)

    def f(off, d):
        return np.frombuffer(np.ascontiguousarray(rec[:, off:off + np.dtype(d).itemsize]).tobytes(), d).astype(float)

    toa = f(0, ">f8")
    pa_dbm, pf, pw, aoa = f(8, ">f4"), f(16, ">f4"), f(20, ">f4"), f(24, ">f4")
    flags = f(28, ">u4").astype(np.int64)
    wrap = 2.0 ** 32 * res_toa_ns / 1000.0                 # µs
    jumps = np.diff(toa) < -wrap / 2
    toa = toa + np.concatenate(([0.0], np.cumsum(jumps) * wrap))
    info = {"Tipo": "SCAN", "name": os.path.basename(path), "formato": "INDRA SCAN/SCATER (" + (os.path.splitext(path)[1] or "sin extensión") + ")",
            "fichero_original": name, "tipo_fichero": tipo, "fichero_padre": padre,
            "rango_pf_MHz": [round(fr[0], 3), round(fr[1], 3)], "rango_aoa": [round(fr[2], 2), round(fr[3], 2)],
            "sensor": SENSORS.get(sensor, str(sensor)), "res_toa_ns": res_toa_ns, "vueltas_contador": int(jumps.sum()),
            "pulsos_cabecera": n_hdr, "pa_unidades": "V sobre 50 ohm (dBm en el fichero)"}
    try:
        info["inicio_utc"] = dt.datetime(t_ini[0], t_ini[1], t_ini[2], t_ini[3], t_ini[4], t_ini[5],
                                         tzinfo=dt.timezone.utc).isoformat()
        info["fin_utc"] = dt.datetime(*t_fin, tzinfo=dt.timezone.utc).isoformat()
    except (ValueError, TypeError):
        pass
    mop = np.where(flags & 2, 3.0, np.where(flags & 1, 1.0, -1.0))
    data = {"toa": toa - toa[0] if n else toa, "pa": dbm_to_volts(pa_dbm), "pw": pw, "pf": pf, "aoa": aoa,
            "imod": flags.astype(float)}
    if (mop >= 0).any():
        data["mop"] = mop
    info["toa0_us"] = float(toa[0]) if n else 0.0
    order = np.argsort(data["toa"], kind="stable")
    if np.any(order != np.arange(n)):
        data = {k: v[order] for k, v in data.items()}
        info["_reordenado"] = True
    return PDWSet(data=data, info=info, source=os.path.abspath(path))
