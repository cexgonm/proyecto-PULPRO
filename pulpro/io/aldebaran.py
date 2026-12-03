"""Ficheros de pulsos del Aldebarán antiguo de INDRA («PROGRAMA ALDEBARAN»), leídos por PrepAldeba.

Cabecera de 1024 bytes de texto (comentarios de longitud fija, ver alde_pars.m) y registros
big-endian de 6 palabras ``uint16`` (12 bytes)::

    w1  bits 0-11: PW en pasos de 50 ns · bit 16 PF errónea · bit 15 AOA errónea
        · bit 14 modulación intrapulso (FMOP) · bit 13 CW            (bits numerados como bitget, 1…16)
    w2  PF × 5/8 MHz
    w3  PA × 1/2 (dB); el original la recorta a 46 y la normaliza a 0…1
    w4  AOA × 360·2⁶/65535 grados
    w5,w6  TOA = (w5·2¹⁶ + w6)/4 µs   (contador de 32 bits a 4 MHz)

Diferencias con alde_prep.m / PrepAldeba.m:

* **Mejora de PULPRO:** el TOA se desenrolla cuando el contador de 32 bits da la vuelta
  (cada 2³²/4 µs ≈ 1074 s); el original no lo hacía.
* **Mejora de PULPRO:** los pulsos marcados (PF o AOA errónea, FMOP, CW) no se borran al
  leer, como hacía el original según las casillas de PrepAldeba; se conservan y se marcan
  en ``imod`` (bits 1 CW, 2 FMOP, 3 AOA, 4 PF, como en SCAN) y en ``mop``, para filtrarlos
  con capas. La PA se normaliza igual que el original.

Los ficheros Aldebarán modernos usan la misma cabecera «SCAN CABECERA…» que el resto de
la familia INDRA y se leen con :mod:`pulpro.io.nscan`.
"""
from __future__ import annotations

import os

import numpy as np

from pulpro.core.pdw import PDWSet

MAGIC = b"PROGRAMA ALDEBARAN"
HEADER = 1024
REC = 12
_COMMENT_FIELDS = (40, 40, 200, 40, 85, 61, 61, 24, 94)


def is_aldebaran(path: str) -> bool:
    with open(path, "rb") as fh:
        return fh.read(len(MAGIC)) == MAGIC


def read_aldebaran(path: str) -> PDWSet:
    b = open(path, "rb").read()
    if not b.startswith(MAGIC):
        raise ValueError(f"{os.path.basename(path)} no es un fichero del Aldebarán antiguo")
    lines, pos = [], 0
    for n in _COMMENT_FIELDS:
        txt = b[pos:pos + n].split(b"\0")[0].decode("latin-1", "replace").strip()
        if txt:
            lines.append(txt)
        pos += n
    n = (len(b) - HEADER) // REC
    s = np.frombuffer(b, ">u2", count=n * 6, offset=HEADER).reshape(n, 6).astype(np.int64)
    w1 = s[:, 0]
    pw = (w1 % 4096) * 50 / 1000.0
    pf = s[:, 1] * 5 / 8.0
    pa_db = s[:, 2] / 2.0
    pa = np.maximum(pa_db, 46.0)
    pa = pa - pa.min()
    pa = pa / pa.max() if pa.max() > 0 else pa
    aoa = s[:, 3] * (360 * 2 ** 6 / 65535)
    toa = (s[:, 4] * 2 ** 16 + s[:, 5]) / 4.0
    wrap = 2.0 ** 32 / 4.0
    jumps = np.diff(toa) < -wrap / 2
    toa = toa + np.concatenate(([0.0], np.cumsum(jumps) * wrap))

    bit = lambda k: (w1 >> (k - 1)) & 1                      # bitget de MATLAB
    bad_pf, bad_aoa, fmop, cw = bit(16), bit(15), bit(14), bit(13)
    imod = cw * 1 + fmop * 2 + bad_aoa * 4 + bad_pf * 8
    mop = np.where(fmop == 1, 3.0, np.where(cw == 1, 1.0, -1.0))
    info = {"Tipo": "ALDEBARAN", "name": os.path.basename(path), "formato": "Aldebarán INDRA antiguo (.ald)",
            "comentario": "\n".join(lines), "vueltas_contador": int(jumps.sum()),
            "pa_unidades": "normalizada 0…1 (como PrepAldeba)",
            "marcados": {"PF errónea": int(bad_pf.sum()), "AOA errónea": int(bad_aoa.sum()),
                         "FMOP": int(fmop.sum()), "CW": int(cw.sum())},
            "toa0_us": float(toa[0]) if n else 0.0}
    import re
    m = re.search(r"Inic:\s*(\d+)/(\d+)/(\d+)\s+(\d+):(\d+):(\d+)", info["comentario"])
    if m:
        d, mo, y, h, mi, se = (int(g) for g in m.groups())
        info["inicio"] = f"{y:04d}-{mo:02d}-{d:02d}T{h:02d}:{mi:02d}:{se:02d}"
    data = {"toa": toa - toa[0] if n else toa, "pa": pa, "pw": pw, "pf": pf, "aoa": aoa,
            "imod": imod.astype(float)}
    if (mop >= 0).any():
        data["mop"] = mop
    return PDWSet(data=data, info=info, source=os.path.abspath(path))
